#!/usr/bin/env python3
"""
LOGO cross-domain calibration: measure binary logit shift between full model
and a LOGO (Leave-One-Generator-Out) model on the held-out generator.

Principle:
  The full model has seen all generators → well-calibrated on in-domain samples.
  The LOGO model lacks a specific generator → simulates test-set domain shift.
  The logit difference Δ = logit_logo - logit_full reveals how much the binary
  head's output shifts when a generator is unseen.

Usage:
  python tools/logo_calibrate.py \
      --config configs/mvad_classifier_v2.yaml \
      --ckpt-full ckpt/mvad_classifier_v2_*/model_best.pth.tar \
      --ckpt-logo ckpt/logo/held_out_Humo/model_best.pth.tar \
      --held-out Humo
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed


def load_model(cfg, ckpt_path, device):
    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    model.eval()
    return model


def extract_logits(model, loader, device):
    """Extract binary logits, 4-class logits, and targets from a data loader."""
    logits_list, logits_4c_list, targets_list, labels_list, ids_list = [], [], [], [], []
    with torch.no_grad():
        for video_list in tqdm(loader, desc="Extracting"):
            output = model(video_list)
            bl = output.get('binary_logits')
            if bl is not None:
                logits_list.append(bl.squeeze(-1).cpu().numpy())
            fl = output.get('logits')
            if fl is not None:
                logits_4c_list.append(fl.squeeze(0).cpu().numpy())
            for v in video_list:
                targets_list.append(0 if v['label'] == 0 else 1)
                labels_list.append(v['label'])
                ids_list.append(v['video_id'])
    return {
        'logits': np.concatenate(logits_list) if logits_list else np.array([]),
        'logits_4c': np.array(logits_4c_list) if logits_4c_list else np.array([]),
        'binary_targets': np.array(targets_list),
        'labels': np.array(labels_list),
        'video_ids': np.array(ids_list),
    }


def main(args):
    cfg = load_config(args.config)

    feat_folder = cfg['dataset']['feat_folder']
    audio_feat_folder = cfg['dataset'].get('audio_feat_folder', None)

    # Use train split since features are in data/features/train/
    split_name = cfg.get('train_split', 'train')

    # Load annotations and filter to held-out generator
    with open(cfg['dataset']['json_file']) as f:
        all_annotations = json.load(f)

    held_out_annotations = [a for a in all_annotations if a['generator'] == args.held_out]
    print(f"Held-out generator '{args.held_out}': {len(held_out_annotations)} samples")

    labels = [a['label'] for a in held_out_annotations]
    label_names = ['RR', 'FR', 'RF', 'FF']
    from collections import Counter
    print(f"  Label distribution: {dict(Counter(labels))}")
    for lbl, name in enumerate(label_names):
        count = labels.count(lbl)
        if count > 0:
            print(f"  {name}: {count} samples")

    # Build dataset for held-out generator only
    temp_json = f"/tmp/logo_cal_{args.held_out}.json"
    with open(temp_json, 'w') as f:
        json.dump(held_out_annotations, f)

    fix_random_seed(42, include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    dataset = make_dataset(
        cfg['dataset_name'], False, split_name,
        json_file=temp_json,
        feat_folder=feat_folder,
        audio_feat_folder=audio_feat_folder,
        input_dim=cfg['dataset']['input_dim'],
        audio_input_dim=cfg['dataset']['audio_input_dim'],
        num_classes=cfg['dataset']['num_classes'],
        max_seq_len=cfg['dataset']['max_seq_len'],
        downsample_rate=cfg['dataset']['downsample_rate'],
        trunc_thresh=cfg['dataset']['trunc_thresh'],
        beats_noise_std=0.0,
    )

    loader = make_data_loader(
        dataset, False, None,
        batch_size=1,
        num_workers=cfg['loader']['num_workers'],
    )

    # Load both models
    print(f"\nLoading full model: {args.ckpt_full}")
    model_full = load_model(cfg, args.ckpt_full, device)

    print(f"Loading LOGO model: {args.ckpt_logo}")
    model_logo = load_model(cfg, args.ckpt_logo, device)

    # Extract logits from both models
    print(f"\nExtracting logits from FULL model on {args.held_out} samples...")
    data_full = extract_logits(model_full, loader, device)

    # Need to reload the dataset/loader since it's a generator
    dataset2 = make_dataset(
        cfg['dataset_name'], False, split_name,
        json_file=temp_json,
        feat_folder=feat_folder,
        audio_feat_folder=audio_feat_folder,
        input_dim=cfg['dataset']['input_dim'],
        audio_input_dim=cfg['dataset']['audio_input_dim'],
        num_classes=cfg['dataset']['num_classes'],
        max_seq_len=cfg['dataset']['max_seq_len'],
        downsample_rate=cfg['dataset']['downsample_rate'],
        trunc_thresh=cfg['dataset']['trunc_thresh'],
        beats_noise_std=0.0,
    )
    loader2 = make_data_loader(dataset2, False, None, batch_size=1, num_workers=cfg['loader']['num_workers'])

    print(f"Extracting logits from LOGO model on {args.held_out} samples...")
    data_logo = extract_logits(model_logo, loader2, device)

    # Clean up temp file
    os.remove(temp_json)

    # Compute shifts
    logits_full = data_full['logits']
    logits_logo = data_logo['logits']
    targets = data_full['binary_targets']
    labels = data_full['labels']

    if len(logits_full) == 0 or len(logits_logo) == 0:
        print("ERROR: No logits extracted. Check model compatibility.")
        return

    # Convert P(real) logits to P(fake) for calibration analysis
    shifts = -logits_logo - (-logits_full)  # shift in fake-logit space = -(real_logit_shift)

    print(f"\n{'='*60}")
    print(f"LOGO Calibration Report: hold-out '{args.held_out}'")
    print(f"{'='*60}")
    print(f"  Samples: {len(shifts)}")

    # Overall shift statistics
    label_names_model = ['RR', 'FR', 'RF', 'FF']  # model internal order (matches training labels)

    print(f"\n  --- Binary Logit Shift (logit_logo - logit_full) ---")
    print(f"  Mean  shift: {shifts.mean():+.4f}")
    print(f"  Median shift: {np.median(shifts):+.4f}")
    print(f"  Std   shift: {shifts.std():.4f}")
    print(f"  Min   shift: {shifts.min():+.4f}")
    print(f"  Max   shift: {shifts.max():+.4f}")

    # Per-label shift breakdown
    for lbl, name in enumerate(label_names_model):
        mask = labels == lbl
        if mask.sum() > 0:
            s = shifts[mask]
            print(f"  {name} ({mask.sum()}): mean={s.mean():+.4f} median={np.median(s):+.4f} std={s.std():.4f}")

    # Binary probability analysis (convert P(real) logits to P(fake))
    probs_full = 1.0 / (1.0 + np.exp(logits_full))  # P(fake) = σ(-logit_real)
    probs_logo = 1.0 / (1.0 + np.exp(logits_logo))
    prob_shifts = probs_logo - probs_full

    preds_full = (probs_full >= 0.5).astype(int)
    preds_logo = (probs_logo >= 0.5).astype(int)

    print(f"\n  --- Binary Probability Analysis ---")
    print(f"  Full  model: mean P(fake)={probs_full.mean():.4f}, pred_fake={(preds_full==1).sum()}/{len(preds_full)}")
    print(f"  LOGO  model: mean P(fake)={probs_logo.mean():.4f}, pred_fake={(preds_logo==1).sum()}/{len(preds_logo)}")
    print(f"  Mean prob shift: {prob_shifts.mean():+.4f}")

    # How many samples flip their binary decision?
    flips = (preds_full != preds_logo).sum()
    full_fake_logo_real = ((preds_full == 1) & (preds_logo == 0)).sum()
    full_real_logo_fake = ((preds_full == 0) & (preds_logo == 1)).sum()
    print(f"\n  Decision flips: {flips}/{len(preds_full)} ({flips/len(preds_full)*100:.1f}%)")
    print(f"    Full→Fake, LOGO→Real: {full_fake_logo_real}")
    print(f"    Full→Real, LOGO→Fake: {full_real_logo_fake}")

    # ── 4-Class logit shift analysis ──
    logits_4c_full = data_full.get('logits_4c', np.array([]))
    logits_4c_logo = data_logo.get('logits_4c', np.array([]))
    shifts_4c = None
    biases_4c = None
    if len(logits_4c_full) > 0 and len(logits_4c_logo) > 0:
        shifts_4c = logits_4c_logo - logits_4c_full  # (N, 4) in model order
        biases_4c = shifts_4c.mean(axis=0)  # (4,) in model order [RR, FR, RF, FF]

        print(f"\n  --- 4-Class Logit Shift (model order: RR, FR, RF, FF) ---")
        for k, name in enumerate(label_names_model):
            print(f"  {name}: mean_shift={biases_4c[k]:+.4f}  std={shifts_4c[:, k].std():.4f}")

        # Per-true-label 4-class shift breakdown
        print(f"\n  --- Per-True-Label 4-Class Shift ---")
        for lbl, name in enumerate(label_names_model):
            mask = labels == lbl
            if mask.sum() > 0:
                s = shifts_4c[mask].mean(axis=0)
                print(f"  True={name} ({mask.sum()}): "
                      f"Δ_RR={s[0]:+.4f}  Δ_FR={s[1]:+.4f}  Δ_RF={s[2]:+.4f}  Δ_FF={s[3]:+.4f}")

        # Verify 4-class accuracy improvement with calibration
        preds_4c_full = np.argmax(logits_4c_full, axis=1)
        preds_4c_logo = np.argmax(logits_4c_logo, axis=1)
        calibrated_4c_logits = logits_4c_logo - biases_4c[None, :]
        preds_4c_cal = np.argmax(calibrated_4c_logits, axis=1)

        acc_full = (preds_4c_full == labels).mean()
        acc_logo = (preds_4c_logo == labels).mean()
        acc_cal = (preds_4c_cal == labels).mean()
        flips_4c = (preds_4c_full != preds_4c_logo).sum()

        print(f"\n  --- 4-Class Calibration Impact ---")
        print(f"  Full model ACC: {acc_full:.4f}")
        print(f"  LOGO model ACC: {acc_logo:.4f}  (flips: {flips_4c}/{len(labels)})")
        print(f"  Calibrated ACC: {acc_cal:.4f}  (improvement: {acc_cal - acc_logo:+.4f})")
        print(f"  Recommended --logo-bias-4class {biases_4c[0]:.4f},{biases_4c[1]:.4f},{biases_4c[2]:.4f},{biases_4c[3]:.4f}  (model order: RR, FR, RF, FF)")

    # Recommended calibration
    if args.recommend_threshold is None:
        biases = np.linspace(shifts.min(), shifts.max(), 200)
        best_bias, best_acc = 0.0, 0.0
        for bias in biases:
            calibrated_logits = logits_logo - bias  # bias on real-logit
            calibrated_probs = 1.0 / (1.0 + np.exp(calibrated_logits))  # P(fake)
            calibrated_preds = (calibrated_probs >= 0.5).astype(int)
            acc = (calibrated_preds == targets).mean()
            if acc > best_acc:
                best_acc = acc
                best_bias = bias
    else:
        best_bias = args.recommend_threshold
        calibrated_logits = logits_logo - best_bias
        calibrated_probs = 1.0 / (1.0 + np.exp(calibrated_logits))
        calibrated_preds = (calibrated_probs >= 0.5).astype(int)
        best_acc = (calibrated_preds == targets).mean()

    print(f"\n  --- Recommended Calibration ---")
    print(f"  Optimal bias (Δ to subtract from logits): {best_bias:+.4f}")
    print(f"  Binary ACC after calibration: {best_acc:.4f}")
    print(f"\n  Usage:")
    print(f"    python tools/infer_test.py ... --logo-bias {best_bias:.4f}")
    if args.extra_bias is not None:
        print(f"    (+ extra bias: {args.extra_bias:+.4f})")

    result = {
        'held_out': args.held_out,
        'n_samples': int(len(shifts)),
        'mean_shift': float(shifts.mean()),
        'median_shift': float(np.median(shifts)),
        'std_shift': float(shifts.std()),
        'recommended_bias': float(best_bias),
        'calibrated_acc': float(best_acc),
        'mean_p_fake_full': float(probs_full.mean()),
        'mean_p_fake_logo': float(probs_logo.mean()),
    }
    if biases_4c is not None:
        result['biases_4c'] = biases_4c.tolist()
        result['acc_4c_full'] = float(acc_full)
        result['acc_4c_logo'] = float(acc_logo)
        result['acc_4c_cal'] = float(acc_cal)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n  Saved to: {args.output}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LOGO cross-domain calibration")
    parser.add_argument("--config", "-c", type=str, required=True, help="Config YAML")
    parser.add_argument("--ckpt-full", type=str, required=True, help="Full model checkpoint")
    parser.add_argument("--ckpt-logo", type=str, required=True, help="LOGO model checkpoint")
    parser.add_argument("--held-out", type=str, required=True, help="Held-out generator name")
    parser.add_argument("--recommend-threshold", type=float, default=None,
                        help="Force a specific bias (skip grid search)")
    parser.add_argument("--extra-bias", type=float, default=None,
                        help="Additional bias to add to recommendation")
    parser.add_argument("--output", "-o", type=str, default="", help="Save result JSON")
    args = parser.parse_args()
    main(args)
