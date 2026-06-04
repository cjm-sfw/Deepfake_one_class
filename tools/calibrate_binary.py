#!/usr/bin/env python3
"""
Calibrate binary head temperature and decision threshold on validation set.

Learns optimal T (temperature scaling) and threshold for binary classification
to maximize competition score on the held-out validation set.

Usage:
    python tools/calibrate_binary.py \
        --config configs/mvad_classifier_v2.yaml \
        --ckpt ckpt/mvad_classifier_v2_*/model_best.pth.tar \
        --val-json data/annotations/mvad_val.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed
from libs.utils.train_utils import (
    calibrate_temperature_binary,
    search_optimal_threshold,
    apply_temperature,
)


def main(args):
    cfg = load_config(args.config)

    cfg['dataset']['json_file'] = args.val_json
    cfg['dataset']['val_json_file'] = args.val_json
    cfg['dataset']['feat_folder'] = "data/features"
    cfg['dataset']['audio_feat_folder'] = "data/audio_features"

    fix_random_seed(42, include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(args.val_json) as f:
        annotations = json.load(f)
    print(f"Validation samples: {len(annotations)}")

    val_dataset = make_dataset(
        cfg['dataset_name'], False, "val",
        json_file=args.val_json,
        feat_folder=cfg['dataset']['feat_folder'],
        audio_feat_folder=cfg['dataset'].get('audio_feat_folder', None),
        input_dim=cfg['dataset']['input_dim'],
        audio_input_dim=cfg['dataset']['audio_input_dim'],
        num_classes=cfg['dataset']['num_classes'],
        max_seq_len=cfg['dataset']['max_seq_len'],
        downsample_rate=cfg['dataset']['downsample_rate'],
        trunc_thresh=cfg['dataset']['trunc_thresh'],
        crop_ratio=cfg['dataset'].get('crop_ratio', None),
        file_prefix=cfg['dataset'].get('file_prefix', None),
        file_ext=cfg['dataset'].get('file_ext', '.npy'),
        beats_noise_std=0.0,
    )

    val_loader = make_data_loader(
        val_dataset, False, None,
        batch_size=1,
        num_workers=cfg['loader']['num_workers'],
    )

    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)

    checkpoint = torch.load(args.ckpt, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    print(f"Loaded checkpoint: {args.ckpt}")

    model.eval()

    binary_logits_all = []
    binary_targets_all = []
    has_binary_head = False

    with torch.no_grad():
        for video_list in tqdm(val_loader, desc="Extracting binary logits"):
            output = model(video_list)
            binary_logits = output.get('binary_logits')
            if binary_logits is not None:
                has_binary_head = True
                binary_logits_all.append(binary_logits.squeeze(-1).cpu().numpy())
            else:
                probs_4c = output['results'][0]['probabilities']
                binary_logits_all.append(np.array([1.0 - probs_4c[0]]))

            for v in video_list:
                label = v['label']
                binary_targets_all.append(0 if label == 0 else 1)

    if not has_binary_head:
        print("[WARNING] No binary head found — using 4class derived binary")

    logits = np.concatenate(binary_logits_all)
    targets = np.array(binary_targets_all)

    # Model logits → logits for P(fake) by flipping (since head predicts P(real))
    fake_logits = -logits
    raw_probs = 1.0 / (1.0 + np.exp(-fake_logits))
    raw_preds = (raw_probs >= 0.5).astype(int)
    raw_acc = accuracy_score(targets, raw_preds)
    raw_f1 = f1_score(targets, raw_preds, zero_division=0)
    print(f"\n{'='*60}")
    print(f"Before Calibration (T=1.0, threshold=0.5)")
    print(f"  ACC: {raw_acc:.4f}  F1: {raw_f1:.4f}")

    temp, nll = calibrate_temperature_binary(fake_logits, targets)
    print(f"\nTemperature Scaling (Guo et al. 2017, minimizing NLL):")
    print(f"  Optimal T: {temp:.4f}  NLL: {nll:.4f}")

    cal_probs = apply_temperature(fake_logits, temp)
    print(f"  Mean P(fake): {cal_probs.mean():.4f} (was {raw_probs.mean():.4f})")

    thresh, f1_th = search_optimal_threshold(cal_probs, targets, metric='f1')
    print(f"\nOptimal Threshold Search (on calibrated probs):")
    print(f"  Best threshold (F1): {thresh:.2f}  F1: {f1_th:.4f}")

    preds_final = (cal_probs >= thresh).astype(int)
    acc_final = accuracy_score(targets, preds_final)
    f1_final = f1_score(targets, preds_final, zero_division=0)
    print(f"\n{'='*60}")
    print(f"After Calibration  |  ACC: {acc_final:.4f}  F1: {f1_final:.4f}")
    print(f"Improvement        |  ACC: {acc_final - raw_acc:+.4f}  F1: {f1_final - raw_f1:+.4f}")

    print(f"\n{'='*60}")
    print("Recommended flags for infer_test.py:")
    print(f"  --temperature {temp:.4f} --threshold {thresh:.2f}")
    print(f"  --temperature {temp:.4f} --threshold 0.50  (optional: keep default threshold)")

    result = {
        'temperature': float(temp),
        'threshold': float(thresh),
        'raw_acc': float(raw_acc),
        'raw_f1': float(raw_f1),
        'cal_acc': float(acc_final),
        'cal_f1': float(f1_final),
    }

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to: {args.output}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate binary head temperature and threshold")
    parser.add_argument("--config", "-c", type=str, required=True, help="Config YAML")
    parser.add_argument("--ckpt", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--val-json", type=str, default="data/annotations/mvad_val.json")
    parser.add_argument("--output", "-o", type=str, default="", help="Save calibration JSON")
    args = parser.parse_args()
    main(args)
