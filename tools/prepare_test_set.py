#!/usr/bin/env python3
"""
Prepare the MVAD test set for inference:
  1. Extract all MP4 files from test.zip
  2. Extract 16kHz mono audio from each MP4 (combined AV)
  3. Generate test annotation JSON

Output:
  /workspace/MAVD/test/<uuid>.mp4     — test videos
  /workspace/MAVD/test/<uuid>.wav     — 16kHz mono audio tracks
  data/annotations/mvad_test.json     — annotation file

Usage:
  python tools/prepare_test_set.py [--num-workers 8] [--overwrite]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager

from tqdm import tqdm

TEST_ZIP = "/root/.cache/modelscope/hub/datasets/MengxueBoBo/MVAD/test/test.zip"
OUTPUT_ROOT = "/workspace/MAVD/test"
ANNOTATION_DIR = "data/annotations"
TEST_JSON = os.path.join(ANNOTATION_DIR, "mvad_test.json")


def _ensure(path):
    os.makedirs(path, exist_ok=True)


def _cleanup(path):
    try:
        if os.path.exists(path):
            os.unlink(path)
    except OSError:
        pass


def _get_mp4_list(zip_path):
    """Return sorted list of MP4 entry names in the test zip."""
    names = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for n in zf.namelist():
            if "__MACOSX" in n or n.startswith("._") or n == "test/":
                continue
            if n.lower().endswith(".mp4"):
                names.append(n)
    return sorted(names)


def extract_one(args):
    """Extract one MP4 and its audio track.

    Returns (uuid, status_string).
    """
    mp4_name, zip_path, output_root, overwrite = args
    uuid = os.path.splitext(os.path.basename(mp4_name))[0]
    mp4_out = os.path.join(output_root, f"{uuid}.mp4")
    wav_out = os.path.join(output_root, f"{uuid}.wav")

    # Extract MP4
    if not os.path.exists(mp4_out) or overwrite:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(mp4_name) as src:
                    with open(mp4_out, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        except Exception as e:
            _cleanup(mp4_out)
            return (uuid, f"fail:mp4_extract:{e}")

    # Extract audio track from MP4 -> 16kHz mono WAV
    if not os.path.exists(wav_out) or overwrite:
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", mp4_out,
                 "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                 "-loglevel", "error", wav_out],
                capture_output=True,
            )
            if result.returncode != 0:
                _cleanup(wav_out)
                return (uuid, "fail:no_audio_track")
        except Exception as e:
            _cleanup(wav_out)
            return (uuid, f"fail:audio_ffmpeg:{e}")

    # Verify audio integrity
    if os.path.getsize(wav_out) < 44:
        _cleanup(wav_out)
        return (uuid, "fail:audio_empty")

    return (uuid, "ok")


def generate_annotation(mp4_names):
    """Build test annotation JSON from MP4 filenames."""
    entries = []
    for i, mp4_name in enumerate(mp4_names):
        uuid = os.path.splitext(os.path.basename(mp4_name))[0]
        entries.append({
            "video_id": i,
            "category": "unknown",
            "generator": "unknown",
            "label": 0,
            "visual_label": 0,
            "audio_label": 0,
            "video_file": f"{uuid}.mp4",
            "audio_file": f"{uuid}.wav",
        })
    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Prepare MVAD test set for inference")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--zip-path", default=TEST_ZIP)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--test-json", default=TEST_JSON)
    args = parser.parse_args()

    _ensure(args.output_root)
    _ensure(os.path.dirname(args.test_json))

    # Phase 1: List MP4s in zip
    print("=" * 60)
    print("Phase 1: Cataloguing test.zip ...")
    mp4_names = _get_mp4_list(args.zip_path)
    print(f"  Found {len(mp4_names)} MP4 files")

    # Phase 2: Generate annotation
    print("\n" + "=" * 60)
    print("Phase 2: Generating test annotation ...")
    entries = generate_annotation(mp4_names)
    with open(args.test_json, "w") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    print(f"  Test JSON → {args.test_json}  ({len(entries)} entries)")

    # Phase 3: Extract
    print("\n" + "=" * 60)
    print(f"Phase 3: Extracting with {args.num_workers} workers ...")
    tasks = [(name, args.zip_path, args.output_root, args.overwrite)
             for name in mp4_names]

    ok = skip = fail = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futures = {pool.submit(extract_one, t): t[0] for t in tasks}
        for f in tqdm(as_completed(futures), total=len(tasks), desc="Extracting"):
            uuid = futures[f]
            try:
                _, status = f.result()
            except Exception as e:
                status = f"fail:{e}"
            if status == "ok":
                ok += 1
            elif "skip" in status:
                skip += 1
            else:
                fail += 1
                if fail <= 5:
                    tqdm.write(f"[ERR] {uuid}: {status}")

    wall = time.perf_counter() - t0
    print(f"\nDone in {wall:.1f}s  —  ok={ok}  skip={skip}  fail={fail}")
    print(f"Output root: {args.output_root}")
    print(f"Annotation:  {args.test_json}")


if __name__ == "__main__":
    main()
