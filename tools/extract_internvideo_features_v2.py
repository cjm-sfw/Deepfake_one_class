#!/usr/bin/env python3
"""
Extract InternVideo-Next video features from the rebuilt MVAD structure.

Reads video paths from the v2 annotation JSON (produced by rebuild_mvad.py),
loads frames via PyAV, runs InternVideo-Next Large, and saves per-frame
spatial-pooled features as .npy.

Prerequisite:
    python tools/rebuild_mvad.py

Model: revliter/internvideo_next_large_p14_res224_f16
Output: (1024, 16) float32 numpy array per video

Usage:
    python tools/extract_internvideo_features_v2.py \
        --annotation data/annotations/mvad_train.json \
        --video-root /workspace/MAVD/train \
        --output-dir data/features/train \
        --device cuda:0 \
        --batch-size 64 \
        --num-workers 8
"""

import argparse
import io
import json
import os
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Lock, Thread

import numpy as np
import torch
from tqdm import tqdm

try:
    import av
    HAS_AV = True
except ImportError:
    HAS_AV = False


class StageTimer:
    """Thread-safe per-stage timing accumulator."""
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

    def report(self, total_videos, total_wall_s):
        if not self.enabled:
            return
        print(f"\n{'=' * 65}")
        print(f"  Timing Report  (videos: {total_videos},  wall: {total_wall_s:.1f}s)")
        print(f"{'=' * 65}")
        print(f"  {'Stage':<25} {'Total':>9} {'Per-Video':>10} {'%Wall':>7}")
        print(f"  {'-' * 53}")
        for name, t in sorted(self._total_s.items(), key=lambda kv: -kv[1]):
            pv_ms = t / total_videos * 1000 if total_videos > 0 else 0.0
            pct = t / total_wall_s * 100 if total_wall_s > 0 else 0.0
            print(f"  {name:<25} {t:>7.1f}s  {pv_ms:>8.1f}ms  {pct:>6.1f}%")
        print(f"  {'-' * 53}")
        if total_wall_s > 0:
            sum_tracked = sum(self._total_s.values())
            overlap = max(0, sum_tracked - total_wall_s)
            print(f"  {'Pipeline overlap (est.)':<25} {overlap:>7.1f}s")
            print(f"  {'Throughput':<25} {total_videos / total_wall_s:>7.1f} videos/s")
        print(f"{'=' * 65}\n")


_timer = StageTimer()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_internvideo_model(device):
    from transformers import AutoModel
    model_name = "revliter/internvideo_next_large_p14_res224_f16"
    print(f"Loading {model_name} ...")
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.float16,
    )
    model = model.to(device).eval()
    print(f"Loaded.  Params: {sum(p.numel() for p in model.parameters()):,}")
    return model


# ---------------------------------------------------------------------------
# Frame loading (PyAV)
# ---------------------------------------------------------------------------

def _get_total_frames(mp4_path):
    """Frame count via ffprobe (metadata only)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-of", "default=nokey=1:noprint_wrappers=1", mp4_path],
            capture_output=True, text=True, timeout=10,
        )
        n = int(r.stdout.strip() or 0)
        if n > 0:
            return n
    except Exception:
        pass
    try:
        with av.open(mp4_path) as c:
            s = c.streams.video[0]
            if s.frames and s.frames > 0:
                return s.frames
            return sum(1 for _ in c.decode(video=0))
    except Exception:
        return 0


def load_frames(mp4_path, num_frames=16):
    """Decode and uniformly sample frames from mp4.

    Returns (num_frames, H, W, 3) uint8 tensor — always exactly num_frames.
    Short videos are zero-padded at the end.  H and W are the video's native
    resolution; the processor handles resizing to 224×224.
    """
    if not HAS_AV:
        raise ImportError("PyAV required: pip install av")

    t0 = time.perf_counter()
    total = _get_total_frames(mp4_path)
    _timer.record("decode:count_frames", time.perf_counter() - t0)

    if total <= 0:
        return torch.zeros(num_frames, 224, 224, 3, dtype=torch.uint8)

    sample_idx = np.linspace(0, total - 1, num_frames, dtype=int)
    idx_set = set(sample_idx.tolist())

    t0 = time.perf_counter()
    sampled_frames = []
    try:
        with av.open(mp4_path) as c:
            fi = 0
            for frame in c.decode(video=0):
                if fi in idx_set:
                    sampled_frames.append(
                        torch.from_numpy(frame.to_ndarray(format='rgb24')))
                    idx_set.discard(fi)
                fi += 1
                if not idx_set:
                    break
    except Exception:
        _timer.record("decode:decode_frames", time.perf_counter() - t0)
        return torch.zeros(num_frames, 224, 224, 3, dtype=torch.uint8)

    _timer.record("decode:decode_frames", time.perf_counter() - t0)

    if len(sampled_frames) == 0:
        return torch.zeros(num_frames, 224, 224, 3, dtype=torch.uint8)

    result = torch.stack(sampled_frames, dim=0)

    # Pad short videos with zeros at the same native resolution
    if result.shape[0] < num_frames:
        pad = torch.zeros(num_frames - result.shape[0],
                          *result.shape[1:], dtype=result.dtype)
        result = torch.cat([result, pad], dim=0)

    return result


# ---------------------------------------------------------------------------
# Decode + preprocess (worker side)
# ---------------------------------------------------------------------------

def decode_and_preprocess(mp4_path, num_frames, processor):
    frames = load_frames(mp4_path, num_frames)
    frame_list = [frames[i] for i in range(frames.shape[0])]
    t0 = time.perf_counter()
    inputs = processor(frame_list, return_tensors="pt")
    _timer.record("gpu:preprocess", time.perf_counter() - t0, n=1)
    return inputs['pixel_values']


# ---------------------------------------------------------------------------
# GPU inference
# ---------------------------------------------------------------------------

def process_batch(model, batch_items, device, num_frames=16):
    video_ids = []
    pv_list = []
    for vid, pv in batch_items:
        pv_list.append(pv)
        video_ids.append(vid)

    t0 = time.perf_counter()
    pv = torch.cat(pv_list, dim=0).permute(0, 2, 1, 3, 4).half().to(
        device, non_blocking=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    _timer.record("gpu:transfer", time.perf_counter() - t0, n=len(batch_items))

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.extract_features(pv)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    _timer.record("gpu:forward", time.perf_counter() - t0, n=len(batch_items))

    t0 = time.perf_counter()
    B, N, C = out.shape
    T = num_frames
    L = N // T
    out = out.reshape(B, T, L, C).mean(dim=2)
    results = []
    for i, vid in enumerate(video_ids):
        feats = out[i].float().cpu().numpy().transpose(1, 0)
        results.append((vid, feats))
    _timer.record("gpu:postprocess", time.perf_counter() - t0, n=len(batch_items))
    return results


# ---------------------------------------------------------------------------
# Producer-consumer
# ---------------------------------------------------------------------------

def decode_producer(items, video_root, num_frames, num_workers,
                    batch_size, q, pbar, processor):
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for bs in range(0, len(items), batch_size):
            be = min(bs + batch_size, len(items))
            batch = items[bs:be]
            fut = {}
            for vid in batch:
                mp4 = os.path.join(video_root, vid["video_file"])
                fut[ex.submit(decode_and_preprocess, mp4, num_frames,
                              processor)] = vid["video_id"]
            decoded = []
            failed = 0
            for f in as_completed(fut):
                vid = fut[f]
                try:
                    decoded.append((vid, f.result()))
                except Exception as e:
                    print(f"[ERR] video_id={vid}: {e}")
                    failed += 1
            if decoded:
                q.put((decoded, failed))
                pbar.update(1)
    q.put(None)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract InternVideo-Next features (v2, rebuilt MVAD)")
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--video-root", required=True,
                        help="Root of extracted videos (e.g. /workspace/MAVD/train)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-timing", action="store_false", dest="timing",
                        default=True)
    args = parser.parse_args()

    _timer.enabled = args.timing
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_internvideo_model(device)

    from transformers import VideoMAEImageProcessor
    processor = VideoMAEImageProcessor.from_pretrained(
        "revliter/internvideo_next_large_p14_res224_f16")
    # import pdb;pdb.set_trace()  # DEBUG
    with open(args.annotation) as f:
        ann = json.load(f)
    if args.limit:
        ann = ann[:args.limit]
        print(f"Limited to {args.limit}")

    os.makedirs(args.output_dir, exist_ok=True)

    to_process = []
    for item in ann:
        out = os.path.join(args.output_dir, f'{item["video_id"]}.npy')
        if os.path.exists(out) and not args.overwrite:
            continue
        mp4 = os.path.join(args.video_root, item["video_file"])
        if not os.path.exists(mp4):
            print(f"[WARN] video_id={item['video_id']}: mp4 missing: {mp4}")
            continue
        to_process.append(item)

    print(f"Videos to process: {len(to_process)} "
          f"(skipped {len(ann) - len(to_process)})")
    if not to_process:
        print("Nothing to do.")
        return

    nb = (len(to_process) + args.batch_size - 1) // args.batch_size
    q = Queue(maxsize=3)
    pbar = tqdm(total=nb, desc="Extracting")

    prod = Thread(target=decode_producer,
                  args=(to_process, args.video_root, args.num_frames,
                        args.num_workers, args.batch_size, q, pbar, processor),
                  daemon=True)
    prod.start()

    ok = 0
    err = 0
    t0 = time.perf_counter()
    try:
        while True:
            tw = time.perf_counter()
            item = q.get()
            _timer.record("main:queue_wait", time.perf_counter() - tw)
            if item is None:
                break
            batch, bf = item
            err += bf
            if not batch:
                continue
            try:
                res = process_batch(model, batch, device, args.num_frames)
            except Exception as e:
                print(f"[ERR] batch inference: {e}")
                err += len(batch)
                continue
            ts = time.perf_counter()
            for vid, feats in res:
                np.save(os.path.join(args.output_dir, f"{vid}.npy"),
                        feats.astype(np.float32))
                ok += 1
            _timer.record("main:np_save", time.perf_counter() - ts, n=len(res))
    finally:
        prod.join(timeout=10)
        pbar.close()

    wall = time.perf_counter() - t0
    print(f"\nDone: ok={ok}, failed={err}")
    print(f"Features → {args.output_dir}")
    _timer.report(total_videos=ok, total_wall_s=wall)


if __name__ == "__main__":
    main()
