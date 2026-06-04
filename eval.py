#!/usr/bin/env python3
"""Evaluation script for One-Class AIGC Detector on validation set."""

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed, compute_competition_metrics


def main(args):
    cfg = load_config(args.config)
    cfg['dataset']['json_file'] = args.val_json
    cfg['dataset']['val_json_file'] = args.val_json
    cfg['dataset']['feat_folder'] = args.feat_folder
    cfg['dataset']['audio_feat_folder'] = args.audio_feat_folder

    fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')

    eval_dataset = make_dataset(
        cfg['dataset_name'], False, cfg['val_split'],
        json_file=args.val_json,
        feat_folder=args.feat_folder,
        audio_feat_folder=args.audio_feat_folder,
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

    eval_loader = make_data_loader(eval_dataset, False, None, batch_size=1, num_workers=4)
    print(f"Eval samples: {len(eval_dataset)}")

    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    print(f"Loaded checkpoint: {args.ckpt}")

    model.eval()
    all_targets, all_preds, all_probs = [], [], []
    all_v_probs, all_a_probs = [], []

    with torch.no_grad():
        for video_list in tqdm(eval_loader, desc="Evaluating"):
            output = model(video_list)
            probs = output['four_probs'].cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(np.argmax(probs, axis=1).tolist())
            for v in video_list:
                all_targets.append(v['label'])

            vp = output['video_real_prob'].cpu().numpy()
            ap = output['audio_real_prob'].cpu().numpy()
            if hasattr(vp, 'tolist'):
                all_v_probs.extend(vp.tolist())
                all_a_probs.extend(ap.tolist())
            else:
                all_v_probs.append(float(vp))
                all_a_probs.append(float(ap))

    metrics = compute_competition_metrics(all_targets, all_probs)
    print(f"\n{'=' * 50}")
    print(f"Evaluation Results ({len(all_targets)} samples)")
    print(f"{'=' * 50}")
    print(f"4-Class: AUC={metrics['auc_4c']:.4f} ACC={metrics['acc_4c']:.4f} AP={metrics['ap_4c']:.4f} F1={metrics['f1_4c']:.4f} Score={metrics['score_4c']:.4f}")
    print(f"Binary:  AUC={metrics['auc_bin']:.4f} ACC={metrics['acc_bin']:.4f} AP={metrics['ap_bin']:.4f} F1={metrics['f1_bin']:.4f} Score={metrics['score_bin']:.4f}")
    print(f"Final:   {metrics['final']:.4f}")

    if args.output_json:
        results = {
            'metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in metrics.items()},
            'all_targets': all_targets,
            'all_preds': all_preds,
        }
        os.makedirs(os.path.dirname(args.output_json) or '.', exist_ok=True)
        with open(args.output_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output_json}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--val-json', type=str, default='data/annotations/mvad_val.json')
    parser.add_argument('--feat-folder', type=str, default='data/features')
    parser.add_argument('--audio-feat-folder', type=str, default='data/audio_features')
    parser.add_argument('--output-json', type=str, default=None)
    args = parser.parse_args()
    main(args)
