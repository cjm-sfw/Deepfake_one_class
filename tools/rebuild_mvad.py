#!/usr/bin/env python3
"""
Rebuild MVAD: walk all zips directly, catalog every video & audio file,
pair them, extract to a clean directory structure, and generate
stratified train/val annotation JSON — all from scratch (no old dependencies).

Directory output:
    /workspace/MAVD/train/{category}/{generator}/
        video_{clean_name}.mp4      ← extracted video
        audio_{clean_name}[_{model}].wav  ← 16 kHz mono PCM WAV

Annotation JSON entry:
    {
        "video_id": 0,                    # sequential, unique per entry
        "category": "real_fake",
        "generator": "internvid",
        "label": 2, "visual_label": 0, "audio_label": 1,
        "video_file": "real_fake/internvid/video_internvid_239.mp4",
        "audio_file": "real_fake/internvid/audio_internvid_239_AudioX.wav",
        "audio_model": "AudioX"
    }

Usage:
    python tools/rebuild_mvad.py [--num-workers 8] [--overwrite]
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool

from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_ROOT = "/root/.cache/modelscope/hub/datasets/MengxueBoBo/MVAD"
OUTPUT_ROOT = "/workspace/MAVD/train"
ANNOTATION_DIR = "data/annotations"
TRAIN_JSON = os.path.join(ANNOTATION_DIR, "mvad_train.json")
VAL_JSON = os.path.join(ANNOTATION_DIR, "mvad_val.json")
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

CATEGORY_MAP = {
    "real_real": {"visual": 0, "audio": 0, "label": 0},
    "fake_real": {"visual": 1, "audio": 0, "label": 1},
    "real_fake": {"visual": 0, "audio": 1, "label": 2},
    "fake_fake": {"visual": 1, "audio": 1, "label": 3},
}

KNOWN_AUDIO_MODELS = [
    "MMAudio", "AudioX", "HunYuan", "FoleyCrafter",
    "foleycrafter", "hunyuan",
]

COMBINED_AV_GENERATORS = {
    "HarmonySet", "talkvid", "Humo",
    "Sora2", "kling1_6", "kling2_1", "kling2_5",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cleanup(path):
    try:
        if os.path.exists(path):
            os.unlink(path)
    except OSError:
        pass


def _ensure(path):
    os.makedirs(path, exist_ok=True)


def _is_junk(name):
    """Skip macOS metadata and DS_Store."""
    if "__MACOSX" in name:
        return True
    base = name.rsplit("/", 1)[-1]
    return base in ("", ".DS_Store") or base.startswith("._")


def _parse_category(zip_rel):
    """'train/real_fake/internvid/... .zip' -> 'real_fake'"""
    parts = zip_rel.replace("\\", "/").split("/")
    return parts[1] if len(parts) >= 2 and parts[0] == "train" else None


def _parse_generator(zip_rel):
    """'train/fake_fake/direct/Sora2/Sora2.zip' -> 'Sora2'"""
    parts = zip_rel.replace("\\", "/").split("/")
    if len(parts) >= 4 and parts[2] in ("direct", "indirect"):
        return parts[3]
    if len(parts) >= 3:
        return parts[2]
    return None


def _parse_audio_model(zip_name):
    """'jimeng_MMAudio.zip' -> 'MMAudio'"""
    for m in KNOWN_AUDIO_MODELS:
        if m.lower() in zip_name.lower():
            return m
    return None


def _extract_numeric_id(filename):
    """'video_HarmonySet_4983.mp4' -> '4983'"""
    m = re.search(r'(\d+)(?=\D*$)', os.path.splitext(filename)[0])
    return m.group(1) if m else "0"


def _clean_video_name(video_in_zip, generator, category):
    """Build a clean, dedup-friendly video stem (no directory, no extension).

    e.g. 'internvid_AudioX/videos/video_internvid_AudioX_239.mp4'
      -> 'video_internvid_239'
    """
    base = os.path.basename(video_in_zip)
    stem = os.path.splitext(base)[0]
    # Remove audio model suffix from stem
    for m in KNOWN_AUDIO_MODELS:
        stem = re.sub(r'_?' + re.escape(m) + r'_?', '_', stem, flags=re.IGNORECASE)
    stem = re.sub(r'_+', '_', stem).strip('_')
    return stem


def _derive_audio_in_zip(video_in_zip, name_list):
    """Given a video path inside a zip, find its paired audio file."""
    candidates = []
    base_no_ext = video_in_zip.rsplit(".", 1)[0]

    # same dir, flac/wav
    for ext in (".flac", ".wav"):
        candidates.append(base_no_ext + ext)
    # videos/ -> audios/ substitution
    if "/videos/" in video_in_zip:
        aud_name = video_in_zip.replace("/videos/", "/audios/")
        aud_no = aud_name.rsplit(".", 1)[0]
        for ext in (".flac", ".wav"):
            candidates.append(aud_no + ext)
    # nested part*/videos/ -> part*/audios/
    for pattern in re.findall(r'/[^/]*/videos/', "/" + video_in_zip):
        aud_name = video_in_zip.replace(pattern, pattern.replace("/videos/", "/audios/"))
        aud_no = aud_name.rsplit(".", 1)[0]
        for ext in (".flac", ".wav"):
            candidates.append(aud_no + ext)

    for c in candidates:
        if c in name_list:
            return c
    return None


# ---------------------------------------------------------------------------
# Phase 1: Catalog all zips
# ---------------------------------------------------------------------------

def catalog_all():
    """Walk every zip, find video+audio pairs.

    Returns:
        records: list of {
            category, generator, av_type, audio_model,
            zip_full, zip_rel,
            video_in_zip, audio_in_zip,
            clean_video_name
        }
    """
    records = []
    train_root = os.path.join(DATA_ROOT, "train")
    zip_count = 0

    for dirpath, _, filenames in os.walk(train_root):
        for fname in sorted(filenames):
            if not fname.lower().endswith(".zip") or fname.startswith("._"):
                continue

            zip_full = os.path.join(dirpath, fname)
            zip_rel = os.path.relpath(zip_full, DATA_ROOT)
            category = _parse_category(zip_rel)
            generator = _parse_generator(zip_rel)
            if not category or not generator:
                continue

            audio_model = _parse_audio_model(fname)
            av_type = "combined" if generator in COMBINED_AV_GENERATORS else "separated"

            try:
                with zipfile.ZipFile(zip_full, "r") as zf:
                    all_names = [n for n in zf.namelist() if not _is_junk(n)]
                    name_set = set(all_names)

                    videos_in_zip = [n for n in all_names if n.lower().endswith(".mp4")]

                    for video_in_zip in sorted(videos_in_zip):
                        clean = _clean_video_name(video_in_zip, generator, category)
                        audio_in_zip = None
                        if av_type == "separated":
                            audio_in_zip = _derive_audio_in_zip(video_in_zip, name_set)

                        records.append({
                            "category": category,
                            "generator": generator,
                            "av_type": av_type,
                            "audio_model": audio_model,
                            "zip_full": zip_full,
                            "zip_rel": zip_rel,
                            "video_in_zip": video_in_zip,
                            "audio_in_zip": audio_in_zip,
                            "clean_video_name": clean,
                        })
                zip_count += 1
            except Exception as e:
                print(f"[WARN] Cannot read {zip_rel}: {e}", file=sys.stderr)

    print(f"Catalogued {zip_count} zips → {len(records)} records")
    return records


# ---------------------------------------------------------------------------
# Phase 2: Split, assign IDs, generate annotation JSON
# ---------------------------------------------------------------------------

def generate_annotations(records, val_ratio=VALIDATION_SPLIT, seed=RANDOM_SEED):
    """Generate train/val annotation entries with file paths.

    Dedup: for separated-AV, the same clean_video_name from different zips
    maps to the SAME video file, but the audio files differ per model.
    """
    rng = random.Random(seed)

    # Group records by (category, generator) for stratification
    by_gen = defaultdict(list)
    for r in records:
        by_gen[(r["category"], r["generator"])].append(r)

    train_entries = []
    val_entries = []
    next_id = 0

    for (cat, gen), items in sorted(by_gen.items()):
        labels = CATEGORY_MAP[cat]
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio))
        val_items = items[:n_val]
        train_items = items[n_val:]

        # Track which clean_video_names have been extracted
        # (so separated-AV entries share the same video file)
        seen_videos = {}  # clean_video_name -> relative video path

        for subset, out_list in [(train_items, train_entries),
                                  (val_items, val_entries)]:
            for r in subset:
                vid = next_id
                next_id += 1

                # Resolve video file path
                if r["clean_video_name"] in seen_videos:
                    video_rel = seen_videos[r["clean_video_name"]]
                else:
                    video_rel = f"{cat}/{gen}/{r['clean_video_name']}.mp4"
                    seen_videos[r["clean_video_name"]] = video_rel

                # Resolve audio file path
                audio_suffix = f"_{r['audio_model']}" if r.get("audio_model") else ""
                audio_rel = f"{cat}/{gen}/{r['clean_video_name']}{audio_suffix}.wav"

                entry = {
                    "video_id": vid,
                    "category": cat,
                    "generator": gen,
                    "label": labels["label"],
                    "visual_label": labels["visual"],
                    "audio_label": labels["audio"],
                    "video_file": video_rel,
                    "audio_file": audio_rel,
                }
                if r.get("audio_model"):
                    entry["audio_model"] = r["audio_model"]
                out_list.append(entry)

    return train_entries, val_entries


# ---------------------------------------------------------------------------
# Phase 3: Extract one pair (worker process)
# ---------------------------------------------------------------------------

def _extract_one(args):
    """Extract video + audio for one (entry, record) pair.

    Returns (video_id, status_string).
    """
    entry, rec, output_root, overwrite = args
    vid = entry["video_id"]
    video_out = os.path.join(output_root, entry["video_file"])
    audio_out = os.path.join(output_root, entry["audio_file"])

    # Skip if both exist
    if (os.path.exists(video_out) and os.path.exists(audio_out)
            and not overwrite):
        return (vid, "skip")

    zip_full = rec["zip_full"]
    video_in_zip = rec["video_in_zip"]
    audio_in_zip = rec["audio_in_zip"]
    av_type = rec["av_type"]

    if not os.path.exists(zip_full):
        return (vid, "fail:zip_missing")

    # --- Extract video ---
    if not os.path.exists(video_out) or overwrite:
        _ensure(os.path.dirname(video_out))
        try:
            with zipfile.ZipFile(zip_full, "r") as zf:
                if video_in_zip not in zf.namelist():
                    return (vid, "fail:video_not_in_zip")
                with zf.open(video_in_zip) as src:
                    with open(video_out, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        except Exception as e:
            _cleanup(video_out)
            return (vid, f"fail:video_extract:{e}")

    # --- Extract audio ---
    if os.path.exists(audio_out) and not overwrite:
        return (vid, "ok")

    _ensure(os.path.dirname(audio_out))

    if av_type == "separated" and audio_in_zip:
        # Extract audio from zip, convert to 16kHz mono WAV
        tmp_ext = audio_in_zip.rsplit(".", 1)[-1].lower()
        tmp_file = audio_out + f".tmp.{tmp_ext}"
        try:
            with zipfile.ZipFile(zip_full, "r") as zf:
                with zf.open(audio_in_zip) as src:
                    with open(tmp_file, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            subprocess.run(
                ["ffmpeg", "-y", "-i", tmp_file,
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                 "-loglevel", "error", audio_out],
                check=True, capture_output=True,
            )
        except Exception as e:
            _cleanup(audio_out)
            return (vid, f"fail:audio_convert:{e}")
        finally:
            _cleanup(tmp_file)

    else:
        # Combined AV: extract audio track from the mp4
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", video_out,
                 "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                 "-loglevel", "error", audio_out],
                capture_output=True,
            )
            if result.returncode != 0:
                _cleanup(audio_out)
                return (vid, "fail:no_audio_track")
        except Exception as e:
            _cleanup(audio_out)
            return (vid, f"fail:audio_ffmpeg:{e}")

    # Verify audio
    if os.path.getsize(audio_out) < 44:
        _cleanup(audio_out)
        return (vid, "fail:audio_empty")

    return (vid, "ok")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Rebuild MVAD from scratch — catalog, extract, annotate")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--train-json", default=TRAIN_JSON)
    parser.add_argument("--val-json", default=VAL_JSON)
    parser.add_argument("--val-ratio", type=float, default=VALIDATION_SPLIT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    t0 = time.perf_counter()

    # Phase 1: Catalog
    print("=" * 60)
    print("Phase 1: Walking all zips ...")
    records = catalog_all()
    n_combined = sum(1 for r in records if r["av_type"] == "combined")
    n_separated = sum(1 for r in records if r["av_type"] == "separated")
    n_with_audio = sum(1 for r in records if r["audio_in_zip"])
    print(f"  Combined-AV: {n_combined},  Separated-AV: {n_separated}")
    print(f"  With in-zip audio: {n_with_audio}")

    # Phase 2: Split + assign IDs
    print("\n" + "=" * 60)
    print("Phase 2: Generating annotations ({:d}:{:d} split) ..."
          .format(int((1 - args.val_ratio) * 100), int(args.val_ratio * 100)))
    train_entries, val_entries = generate_annotations(
        records, args.val_ratio, args.seed)

    # Print stats
    for label, entries in [("train", train_entries), ("val", val_entries)]:
        cat_cnt = defaultdict(int)
        gen_cnt = defaultdict(int)
        for e in entries:
            cat_cnt[e["category"]] += 1
            gen_cnt[e["generator"]] += 1
        print(f"  [{label}] {len(entries)} entries")
        for c in sorted(cat_cnt):
            print(f"    {c}: {cat_cnt[c]}")
        for g in sorted(gen_cnt):
            print(f"      {g}: {gen_cnt[g]}")

    # Save annotations NOW (before extraction, so user can inspect)
    os.makedirs(os.path.dirname(args.train_json), exist_ok=True)
    with open(args.train_json, "w") as f:
        json.dump(train_entries, f, indent=2, ensure_ascii=False)
    with open(args.val_json, "w") as f:
        json.dump(val_entries, f, indent=2, ensure_ascii=False)
    print(f"\n  Train JSON → {args.train_json}")
    print(f"  Val JSON   → {args.val_json}")

    # Phase 3: Extract
    print("\n" + "=" * 60)
    print(f"Phase 3: Extracting with {args.num_workers} workers ...")

    # Build a lookup: video_file -> zip info for extraction
    # For combined generators: each entry's video comes from its catalog record
    # For separated generators: entries sharing clean_video_name come from different zips
    # We need to map each annotation entry back to its catalog record
    #
    # Strategy: build (category, generator, clean_video_name, audio_model) -> record map
    record_map = {}
    for r in records:
        key = (r["category"], r["generator"], r["clean_video_name"],
               r.get("audio_model"))
        record_map[key] = r

    # Build tasks: (entry, record, output_root, overwrite)
    tasks = []
    for entry in train_entries + val_entries:
        cat = entry["category"]
        gen = entry["generator"]
        clean = entry["video_file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        model = entry.get("audio_model")
        key = (cat, gen, clean, model)
        rec = record_map.get(key)
        if rec:
            tasks.append((entry, rec, args.output_root, args.overwrite))
        else:
            print(f"[WARN] No source record for {key}")

    ok = skip = fail = 0

    with Pool(args.num_workers) as pool:
        for vid, status in tqdm(
            pool.imap_unordered(_extract_one, tasks, chunksize=8),
            total=len(tasks), desc="Extracting",
        ):
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                if fail <= 5:
                    tqdm.write(f"[ERR] video_id={vid}: {status}")

    wall = time.perf_counter() - t0
    print(f"\nDone in {wall:.1f}s  —  ok={ok}  skip={skip}  fail={fail}")
    print(f"Output root: {args.output_root}")


if __name__ == "__main__":
    main()
