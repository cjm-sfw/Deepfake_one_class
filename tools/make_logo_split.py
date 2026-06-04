#!/usr/bin/env python3
"""
Generate LOGO (Leave-One-Generator-Out) train/val split for One-Class training.

Strategy:
  For each 4-class category, hold out one generator as validation.
  Validation generators are NEVER seen during training → domain generalization test.

Split plan:
  Train:  talkvid (RR),   Humo 80% (FR),  openvid+msrvtt (RF),  jimeng+Sora2+pika (FF)
  Val:    HarmonySet(RR), Humo 20% (FR),  internvid (RF),       klingO1+kling2_1+kling1_6+kling2_5 (FF)

  FR can't do LOGO (only 1 generator Humo) → random 80/20 split.

Output: data/annotations/mvad_train_logo.json, data/annotations/mvad_val_logo.json
"""

import json
import os
import random
import sys

TRAIN_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "annotations", "mvad_train.json")
VAL_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "annotations", "mvad_val.json")

# Generator split plan
TRAIN_GENS = {
    'talkvid',           # RR
    'Humo',              # FR (will be split 80/20 later)
    'openvid', 'msrvtt', # RF
    'jimeng', 'Sora2', 'pika',  # FF
}

VAL_GENS = {
    'HarmonySet',        # RR → unseen
    'internvid',         # RF → unseen
    'klingO1', 'kling2_1', 'kling1_6', 'kling2_5',  # FF → unseen
}

# + Humo will be randomly split 80/20


def main():
    # Load original data
    with open(TRAIN_JSON) as f:
        orig_train = json.load(f)
    with open(VAL_JSON) as f:
        orig_val = json.load(f)

    all_data = orig_train + orig_val
    random.seed(42)

    train_pool = []
    val_pool = []
    humo_samples = []

    for d in all_data:
        gen = d['generator']
        if gen == 'Humo':
            humo_samples.append(d)
        elif gen in VAL_GENS:
            val_pool.append(d)
        elif gen in TRAIN_GENS:
            train_pool.append(d)
        else:
            print(f"[WARN] Unknown generator: {gen}, putting in val")
            val_pool.append(d)

    # Split Humo 80/20
    random.shuffle(humo_samples)
    n_humo = len(humo_samples)
    n_humo_train = int(n_humo * 0.8)
    train_pool.extend(humo_samples[:n_humo_train])
    val_pool.extend(humo_samples[n_humo_train:])

    # Keep original video_ids (feature files are keyed by them)
    train_pool.sort(key=lambda x: x['video_id'])
    val_pool.sort(key=lambda x: x['video_id'])

    print(f"LOGO split complete:")
    print(f"  Train: {len(train_pool):,} samples")
    print(f"  Val:   {len(val_pool):,} samples")

    # Per-class breakdown
    from collections import defaultdict, Counter
    print()

    for name, data in [('Train', train_pool), ('Val', val_pool)]:
        print(f"--- {name} ---")
        cls_counts = Counter(d['label'] for d in data)
        label_names = {0: 'RR', 1: 'FR', 2: 'RF', 3: 'FF'}
        for cls_id in range(4):
            cn = label_names[cls_id]
            cnt = cls_counts.get(cls_id, 0)
            total = len(data)
            print(f"  {cn}: {cnt:>7,} ({cnt/total*100:.1f}%)")
        print(f"  合计:  {len(data):>7,}")

        # Generator breakdown
        gen_counts = Counter(d['generator'] for d in data)
        print(f"  Generators:")
        for gen, cnt in gen_counts.most_common():
            print(f"    {gen:<20} {cnt:>7,}")

    # Save
    output_dir = "data/annotations"
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "mvad_train_logo.json")
    val_path = os.path.join(output_dir, "mvad_val_logo.json")

    with open(train_path, 'w') as f:
        json.dump(train_pool, f)
    with open(val_path, 'w') as f:
        json.dump(val_pool, f)

    print(f"\nSaved:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"\nUsage:")
    print(f"  python train.py --config configs/one_class_logo.yaml")
    print(f"  (config uses json_file: data/annotations/mvad_train_logo.json)")


if __name__ == '__main__':
    if not os.path.exists(TRAIN_JSON):
        print(f"ERROR: {TRAIN_JSON} not found")
        print("Run from Deepfake_Project_one_class/ directory")
        sys.exit(1)
    main()
