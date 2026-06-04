#!/usr/bin/env python3
"""
Extract BEATs audio features from rebuilt MVAD audio WAV files.

Reads audio paths from the v2 annotation JSON (produced by rebuild_mvad.py),
loads 16kHz mono WAV files, runs BEATs iter3+ in batched GPU inference,
and saves frame-level features as .npy.

Prerequisite:
    python tools/rebuild_mvad.py

Model checkpoint: /workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt
Output shape: (T, 768) where T varies per audio (~ duration_s × 100).

Usage:
    python tools/extract_audio_features_v2.py \
        --annotation data/annotations/mvad_train.json \
        --audio-root /workspace/MAVD/train \
        --output-dir data/audio_features/train \
        --ckpt /workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt \
        --device cuda:0 \
        --batch-size 16 \
        --num-workers 4
        
    python tools/extract_audio_features_v2.py \
        --annotation data/annotations/mvad_val.json \
        --audio-root /workspace/MAVD/train \
        --output-dir data/audio_features/val \
        --ckpt /workspace/codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt \
        --device cuda:0 \
        --batch-size 16 \
        --num-workers 4
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Lock, Thread

import numpy as np
import torch
import torchaudio
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BEATS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "..", "codes", "beats")
BEATS_DIR = os.path.abspath(BEATS_DIR)
sys.path.insert(0, BEATS_DIR)
from BEATs import BEATs, BEATsConfig


class StageTimer:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self._lock = Lock()
        self._total_s = defaultdict(float)
        self._count = defaultdict(int)

    def record(self, name, dt_s, n=1):
        if not self.enabled:
            return
        with self._lock:
            self._total_s[name] += dt_s
            self._count[name] += n

    def report(self, total_items, total_wall_s):
        if not self.enabled:
            return
        print(f"\n{'=' * 65}")
        print(f"  Timing Report  (items: {total_items},  wall: {total_wall_s:.1f}s)")
        for name, t in sorted(self._total_s.items(), key=lambda kv: -kv[1]):
            pv = t / total_items * 1000 if total_items else 0
            pc = t / total_wall_s * 100 if total_wall_s else 0
            print(f"  {name:<25} {t:>7.1f}s  {pv:>8.1f}ms  {pc:>6.1f}%")
        if total_wall_s > 0:
            print(f"  {'Throughput':<25} {total_items / total_wall_s:>7.1f} items/s")
        print(f"{'=' * 65}\n")


_timer = StageTimer()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_beats(ckpt_path, device):
    print(f"Loading BEATs from {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = BEATsConfig(ckpt["cfg"])
    cfg.finetuned_model = False
    model = BEATs(cfg)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.to(device).eval()
    print(f"Loaded.  Params: {sum(p.numel() for p in model.parameters()):,}")
    return model


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_audio(wav_path, target_sr=16000):
    if os.path.getsize(wav_path) < 44:
        raise ValueError(f"WAV too small: {wav_path}")
    with open(wav_path, "rb") as fh:
        if fh.read(4) != b"RIFF":
            raise ValueError(f"Bad WAV header: {wav_path}")

    wf, sr = torchaudio.load(wav_path)
    if wf.shape[0] > 1:
        wf = wf.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wf = torchaudio.functional.resample(wf, sr, target_sr)
    return wf.squeeze(0)


def get_audio_length(wav_path):
    if os.path.getsize(wav_path) < 44:
        return 0, 0
    with open(wav_path, "rb") as fh:
        if fh.read(4) != b"RIFF":
            return 0, 0
    try:
        info = torchaudio.info(wav_path)
        return info.num_frames, info.sample_rate
    except Exception:
        return 0, 0


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def compute_t_patch(n_samples, sample_rate=16000):
    fl = 0.025; fs = 0.010
    dur = n_samples / sample_rate
    if dur < fl:
        return 0
    tfbank = int((dur - fl) / fs) + 1
    return max(0, (tfbank - 16) // 16 + 1)


def extract_batch(model, waveforms, lengths, device):
    B = len(waveforms)
    max_len = max(w.shape[0] for w in waveforms)
    padded = torch.zeros(B, max_len)
    for i, w in enumerate(waveforms):
        padded[i, :w.shape[0]] = w
    padded = padded.to(device)

    with torch.no_grad():
        feats, _ = model.extract_features(padded, padding_mask=None)

    results = []
    for i, n in enumerate(lengths):
        tp = compute_t_patch(n)
        if tp <= 0:
            results.append(np.zeros((1, 768), dtype=np.float32))
            continue
        t_actual = min(tp, feats.shape[1])
        results.append(feats[i, :t_actual, :].float().cpu().numpy())
    return results


# ---------------------------------------------------------------------------
# Producer-consumer
# ---------------------------------------------------------------------------

def audio_producer(items, audio_root, num_workers, batch_size, q, pbar):
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for bs in range(0, len(items), batch_size):
            be = min(bs + batch_size, len(items))
            batch = items[bs:be]
            fut = {}
            for item in batch:
                wav = os.path.join(audio_root, item["audio_file"])
                fut[ex.submit(load_audio, wav)] = item["video_id"]
            wfs, vids, lengths = [], [], []
            failed = 0
            for f in as_completed(fut):
                vid = fut[f]
                try:
                    w = f.result()
                    wfs.append(w)
                    vids.append(vid)
                    lengths.append(w.shape[0])
                except Exception as e:
                    print(f"[ERR] video_id={vid}: {e}")
                    failed += 1
            if wfs:
                q.put((vids, wfs, lengths, failed))
                pbar.update(1)
    q.put(None)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract BEATs audio features (v2, rebuilt MVAD)")
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--audio-root", required=True,
                        help="Root of extracted audios (e.g. /workspace/MAVD/train)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ckpt", default="codes/beats/ckpts/BEATs_iter3_plus_AS2M.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-timing", action="store_false", dest="timing",
                        default=True)
    args = parser.parse_args()

    _timer.enabled = args.timing
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_beats(args.ckpt, device)

    with open(args.annotation) as f:
        ann = json.load(f)
    if args.limit:
        ann = ann[:args.limit]
        print(f"Limited to {args.limit}")

    # Pre-scan for bucketing
    print("Scanning audio lengths ...")
    annotated = []
    for item in tqdm(ann, desc="Scanning"):
        vid = item["video_id"]
        out = os.path.join(args.output_dir, f"{vid}.npy")
        if os.path.exists(out) and not args.overwrite:
            continue
        wav = os.path.join(args.audio_root, item["audio_file"])
        if not os.path.exists(wav):
            print(f"[WARN] video_id={vid}: wav missing")
            continue
        n, sr = get_audio_length(wav)
        if n <= 0:
            print(f"[WARN] video_id={vid}: cannot read length")
            continue
        if sr != 16000 and sr > 0:
            n = int(n * 16000 / sr)
        annotated.append((item, n))

    if not annotated:
        print("Nothing to do.")
        return

    annotated.sort(key=lambda x: -x[1])
    to_process = [item for item, _ in annotated]
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Items to process: {len(to_process)} "
          f"(skipped {len(ann) - len(to_process)})")

    nb = (len(to_process) + args.batch_size - 1) // args.batch_size
    q = Queue(maxsize=3)
    pbar = tqdm(total=nb, desc="Extracting")

    prod = Thread(target=audio_producer,
                  args=(to_process, args.audio_root, args.num_workers,
                        args.batch_size, q, pbar), daemon=True)
    prod.start()

    ok = err = 0
    t0 = time.perf_counter()
    try:
        while True:
            tw = time.perf_counter()
            item = q.get()
            _timer.record("main:queue_wait", time.perf_counter() - tw)
            if item is None:
                break
            vids, wfs, lens, bf = item
            err += bf
            if not vids:
                continue
            try:
                flist = extract_batch(model, wfs, lens, device)
            except Exception as e:
                print(f"[ERR] batch inference: {e}")
                err += len(vids)
                continue
            ts = time.perf_counter()
            for vid, feats in zip(vids, flist):
                np.save(os.path.join(args.output_dir, f"{vid}.npy"),
                        feats.astype(np.float32))
                ok += 1
            _timer.record("main:np_save", time.perf_counter() - ts, n=len(vids))
    finally:
        prod.join(timeout=10)
        pbar.close()

    wall = time.perf_counter() - t0
    print(f"\nDone: ok={ok}, failed={err}")
    print(f"Features → {args.output_dir}")
    _timer.report(total_items=ok, total_wall_s=wall)


if __name__ == "__main__":
    main()
