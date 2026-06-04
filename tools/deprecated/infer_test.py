#!/usr/bin/env python3
"""
Inference script for One-Class AIGC Detector — generates submission files.

One-class model inference:
  - P(video is real) from video channel
  - P(audio is real) from audio channel
  - Combined via independent product decomposition for binary and 4-class

Submission format:
  binary.txt:     video_path 0_pred 1_pred          (0=Real, 1=Fake)
  four_class.txt: video_path RR_pred FF_pred FR_pred RF_pred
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


def main(args):
    if not os.path.isfile(args.config):
        raise ValueError(f"Config file not found: {args.config}")
    cfg = load_config(args.config)

    cfg['dataset']['json_file'] = args.test_json
    cfg['dataset']['val_json_file'] = args.test_json
    cfg['dataset']['feat_folder'] = "data/features"
    cfg['dataset']['audio_feat_folder'] = "data/audio_features"

    fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(args.test_json) as f:
        annotations = json.load(f)
    print(f"Test samples: {len(annotations)}")

    test_dataset = make_dataset(
        cfg['dataset_name'], False, "test",
        json_file=args.test_json,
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

    test_loader = make_data_loader(test_dataset, False, None, batch_size=1, num_workers=cfg['loader']['num_workers'])

    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    if 'model' in checkpoint:
        missing_keys, _ = model.load_state_dict(checkpoint['model'], strict=False)
    else:
        missing_keys, _ = model.load_state_dict(checkpoint, strict=False)
    if missing_keys:
        print(f"[INFO] Missing keys from checkpoint: {missing_keys}")
    print(f"Loaded checkpoint: {args.ckpt}")

    model.eval()

    # TTA support
    tta_enabled = args.tta_passes > 1
    if tta_enabled:
        print(f"[TTA] Running {args.tta_passes} MC Dropout passes")
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()

    all_results = []
    n_missing = 0

    with torch.no_grad():
        for video_list in tqdm(test_loader, desc="Inference"):
            v_feat = video_list[0].get('video_feats', None)
            if v_feat is not None and v_feat.abs().sum() == 0:
                n_missing += 1

            if tta_enabled and args.tta_passes > 1:
                v_real_sum, a_real_sum = 0.0, 0.0
                for _ in range(args.tta_passes):
                    output = model(video_list)
                    v_real_sum += output['video_real_prob'].cpu().numpy()
                    a_real_sum += output['audio_real_prob'].cpu().numpy()
                p_v_real = float(v_real_sum / args.tta_passes)
                p_a_real = float(a_real_sum / args.tta_passes)
            else:
                output = model(video_list)
                vrp = output['video_real_prob']
                arp = output['audio_real_prob']
                if hasattr(vrp, 'item'):
                    p_v_real = vrp.item()
                    p_a_real = arp.item()
                else:
                    p_v_real = float(vrp)
                    p_a_real = float(arp)

            p_v_fake = 1.0 - p_v_real
            p_a_fake = 1.0 - p_a_real

            prob_rr = p_v_real * p_a_real
            prob_ff = p_v_fake * p_a_fake
            prob_fr = p_v_fake * p_a_real
            prob_rf = p_v_real * p_a_fake

            total_p = prob_rr + prob_ff + prob_fr + prob_rf
            if total_p > 0:
                prob_rr /= total_p
                prob_ff /= total_p
                prob_fr /= total_p
                prob_rf /= total_p

            video_id = video_list[0].get('video_id', 0)
            if video_id < len(annotations):
                video_file = annotations[video_id]['video_file']
            else:
                video_file = f"{video_id}.mp4"

            prob_real = prob_rr
            prob_forged = prob_ff + prob_fr + prob_rf

            all_results.append({
                'video_file': video_file,
                'prob_real': float(prob_real),
                'prob_forged': float(prob_forged),
                'prob_rr': float(prob_rr),
                'prob_fr': float(prob_fr),
                'prob_rf': float(prob_rf),
                'prob_ff': float(prob_ff),
            })

    if n_missing > 0:
        print(f"\n[WARNING] {n_missing}/{len(annotations)} samples have zero features")

    os.makedirs(args.output_dir, exist_ok=True)
    binary_path = os.path.join(args.output_dir, "binary.txt")
    fourclass_path = os.path.join(args.output_dir, "four_class.txt")

    with open(binary_path, "w") as fbin, open(fourclass_path, "w") as f4c:
        fbin.write("video_path,0_pred,1_pred\n")
        f4c.write("video_path,0_pred,1_pred,2_pred,3_pred\n")
        for r in all_results:
            vf = r['video_file']
            fbin.write(f"{vf} {r['prob_real']:.4f} {r['prob_forged']:.4f}\n")
            f4c.write(f"{vf} {r['prob_rr']:.4f} {r['prob_ff']:.4f} {r['prob_fr']:.4f} {r['prob_rf']:.4f}\n")

    print(f"\nSubmission files written to {args.output_dir}:")
    print(f"  Binary:  {binary_path}  ({len(all_results)} lines)")
    print(f"  4-Class: {fourclass_path}  ({len(all_results)} lines)")

    pred_forged = sum(1 for r in all_results if r['prob_forged'] > r['prob_real'])
    total = len(all_results)
    print(f"\nPrediction distribution ({total} samples):")
    print(f"  Forged (binary):  {pred_forged} ({pred_forged / total * 100:.1f}%)")
    pred_rr = sum(1 for r in all_results if r['prob_rr'] >= max(r['prob_fr'], r['prob_rf'], r['prob_ff']))
    pred_ff = sum(1 for r in all_results if r['prob_ff'] >= max(r['prob_rr'], r['prob_fr'], r['prob_rf']))
    pred_fr = sum(1 for r in all_results if r['prob_fr'] >= max(r['prob_rr'], r['prob_rf'], r['prob_ff']))
    pred_rf = sum(1 for r in all_results if r['prob_rf'] >= max(r['prob_rr'], r['prob_fr'], r['prob_ff']))
    print(f"  RR: {pred_rr} ({pred_rr / total * 100:.1f}%)")
    print(f"  FF: {pred_ff} ({pred_ff / total * 100:.1f}%)")
    print(f"  FR: {pred_fr} ({pred_fr / total * 100:.1f}%)")
    print(f"  RF: {pred_rf} ({pred_rf / total * 100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--test-json", type=str, default="data/annotations/mvad_test.json")
    parser.add_argument("--output-dir", "-o", type=str, default="submissions_oneclass")
    parser.add_argument("--tta-passes", type=int, default=1)
    args = parser.parse_args()
    main(args)
