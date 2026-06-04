#!/usr/bin/env python3
"""
LOGO (Leave-One-Generator-Out) Training Script for MVAD.

Trains models with one generator held out for validation to measure
domain generalization performance. Can be run for a single generator
or loop through all generators.

Usage:
  # Train holding out a specific generator
  python tools/train_logo.py --config configs/mvad_classifier_v2.yaml \
      --held-out Humo --output ckpt/logo_Humo

  # Train holding out all generators sequentially
  python tools/train_logo.py --config configs/mvad_classifier_v2.yaml \
      --all-generators --output ckpt/logo
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pprint import pprint

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libs.core import load_config
from libs.datasets import MVADDataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import (
    train_one_epoch, valid_one_epoch,
    save_checkpoint, make_optimizer, make_scheduler,
    fix_random_seed, ModelEma,
)


def create_logo_split(annotations, held_out_generator):
    """Split annotations into train (without held_out) and val (held_out only)."""
    train_anns = [a for a in annotations if a['generator'] != held_out_generator]
    val_anns = [a for a in annotations if a['generator'] == held_out_generator]
    return train_anns, val_anns


def build_logo_dataset(annotations, cfg, is_training, split_name, feat_folder, audio_feat_folder):
    """Build an MVADDataset from a list of annotation dicts."""
    ds = MVADDataset(
        is_training=is_training,
        split=split_name,
        json_file=None,
        feat_folder=feat_folder,
        audio_feat_folder=audio_feat_folder,
        input_dim=cfg['dataset']['input_dim'],
        audio_input_dim=cfg['dataset']['audio_input_dim'],
        num_classes=cfg['dataset']['num_classes'],
        max_seq_len=cfg['dataset']['max_seq_len'],
        downsample_rate=cfg['dataset']['downsample_rate'],
        trunc_thresh=cfg['dataset']['trunc_thresh'],
        crop_ratio=cfg['dataset'].get('crop_ratio', None),
        file_prefix=cfg['dataset'].get('file_prefix', None),
        file_ext=cfg['dataset'].get('file_ext', '.npy'),
        beats_noise_std=cfg['dataset'].get('beats_noise_std', 0.0) if is_training else 0.0,
        preloaded_annotations=annotations,
    )
    return ds


def train_one_logo(cfg, annotations, held_out_generator, ckpt_folder, device, rng_generator):
    """Train a model for one LOGO split and return validation CBA."""
    print(f"\n{'='*60}")
    print(f"LOGO: holding out generator '{held_out_generator}'")
    print(f"{'='*60}")

    train_anns, val_anns = create_logo_split(annotations, held_out_generator)

    train_counts = Counter(a['label'] for a in train_anns)
    val_counts = Counter(a['label'] for a in val_anns)
    print(f"  Train: {len(train_anns)} samples, labels={dict(train_counts)}")
    print(f"  Val:   {len(val_anns)} samples, labels={dict(val_counts)}")

    feat_folder = cfg['dataset']['feat_folder']
    audio_feat_folder = cfg['dataset'].get('audio_feat_folder', None)

    train_dataset = build_logo_dataset(train_anns, cfg, True, cfg['train_split'],
                                       feat_folder, audio_feat_folder)
    val_dataset = build_logo_dataset(val_anns, cfg, False, cfg['train_split'],
                                     feat_folder, audio_feat_folder)

    train_loader = make_data_loader(
        train_dataset, True, rng_generator,
        batch_size=cfg['loader']['batch_size'],
        num_workers=cfg['loader']['num_workers'],
        balanced_sampling=cfg['loader'].get('balanced_sampling', False),
    )
    val_loader = make_data_loader(
        val_dataset, False, None,
        batch_size=1,
        num_workers=cfg['loader']['num_workers'],
    )

    if hasattr(train_dataset, '_class_counts'):
        cfg_cp = dict(cfg['model'])
        cfg_cp['class_counts'] = train_dataset._class_counts.tolist()
    else:
        cfg_cp = cfg['model']

    model = make_meta_arch(cfg['model_name'], **cfg_cp)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    optimizer = make_optimizer(model, cfg['opt'])
    scheduler = make_scheduler(optimizer, cfg['opt'])

    tb_writer = SummaryWriter(os.path.join(ckpt_folder, 'logs'))

    best_cba = 0.0
    best_epoch = 0

    for epoch in range(1, cfg['opt']['epochs'] + 1):
        print(f"\n  --- Epoch {epoch}/{cfg['opt']['epochs']} ---")
        train_losses = train_one_epoch(model, train_loader, optimizer, epoch, tb_writer, cfg)

        if cfg['opt'].get('warmup', False) and epoch <= cfg['opt'].get('warmup_epochs', 1):
            pass
        else:
            if scheduler is not None:
                scheduler.step()

        val_losses = valid_one_epoch(model, val_loader, epoch, tb_writer, cfg)

        cba = val_losses.get('cba', val_losses['accuracy'])
        final = val_losses.get('final', 0)
        if cba > best_cba:
            best_cba = cba
            best_epoch = epoch

            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_cba': best_cba,
                'cfg': cfg,
                'held_out_generator': held_out_generator,
            }
            save_checkpoint(checkpoint, ckpt_folder, True, f'epoch_{epoch:03d}.pth.tar')
            print(f"  >> New best CBA: {best_cba:.4f}")

        latest_path = os.path.join(ckpt_folder, 'latest.pth.tar')
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'best_cba': best_cba,
            'held_out_generator': held_out_generator,
        }, latest_path)

    tb_writer.close()
    return best_cba


def main(args):
    if not os.path.isfile(args.config):
        raise ValueError(f"Config file not found: {args.config}")
    cfg = load_config(args.config)

    with open(cfg['dataset']['json_file']) as f:
        annotations = json.load(f)

    rng_generator = fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    if args.quick > 0:
        cfg['opt']['epochs'] = args.quick
        cfg['opt']['schedule_type'] = 'cosine'
        cfg['opt']['warmup_epochs'] = 0
        print(f"[Quick mode] epochs={args.quick}, schedule=cosine")

    os.makedirs(args.output, exist_ok=True)

    if args.all_generators:
        generators = sorted(set(a['generator'] for a in annotations))
        print(f"Training LOGO across {len(generators)} generators: {generators}")

        all_results = {}
        for gen in generators:
            gen_dir = os.path.join(args.output, f"held_out_{gen}")
            os.makedirs(gen_dir, exist_ok=True)

            rng_generator = fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)
            cba = train_one_logo(cfg, annotations, gen, gen_dir, device, rng_generator)
            all_results[gen] = cba
            print(f"\n  {gen}: Best CBA = {cba:.4f}")

        print(f"\n{'='*60}")
        print("LOGO Results Summary:")
        print(f"{'='*60}")
        for gen, cba in sorted(all_results.items(), key=lambda x: x[1]):
            print(f"  {gen:20s}: CBA = {cba:.4f}")

        mean_cba = np.mean(list(all_results.values()))
        print(f"\n  Mean CBA across generators: {mean_cba:.4f}")

        results_path = os.path.join(args.output, "logo_results.json")
        with open(results_path, 'w') as f:
            json.dump({k: float(v) for k, v in all_results.items()}, f, indent=2)
        print(f"Results saved to {results_path}")

    else:
        held_out = args.held_out
        rng_generator = fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)
        cba = train_one_logo(cfg, annotations, held_out, args.output, device, rng_generator)
        print(f"\n  {held_out}: Best CBA = {cba:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LOGO Leave-One-Generator-Out Training")
    parser.add_argument("--config", "-c", type=str, required=True, help="Config YAML")
    parser.add_argument("--held-out", type=str, default=None, help="Generator to hold out")
    parser.add_argument("--all-generators", action="store_true", help="Loop through all generators")
    parser.add_argument("--output", "-o", type=str, default="./ckpt/logo", help="Output directory")
    parser.add_argument("--quick", type=int, default=0,
                        help="Quick diagnostic: train only N epochs (overrides config)")
    args = parser.parse_args()

    if not args.all_generators and args.held_out is None:
        parser.error("Must specify --held-out or --all-generators")

    main(args)
