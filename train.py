#!/usr/bin/env python3
"""Training entry point for One-Class AIGC Detector."""

import argparse
import os
import time
from pprint import pprint

import torch
from torch.utils.tensorboard import SummaryWriter

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import (
    train_one_epoch, valid_one_epoch, save_checkpoint,
    make_optimizer, make_scheduler, fix_random_seed,
)


def main(args):
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError(f"Config file does not exist: {args.config}")
    pprint(cfg)

    if not os.path.exists(cfg.get('output_folder', './ckpt')):
        os.makedirs(cfg.get('output_folder', './ckpt'), exist_ok=True)
    cfg_filename = os.path.basename(args.config).replace('.yaml', '')
    if len(args.output) == 0:
        ts = time.strftime("%Y_%m_%d_%H_%M_%S")
        ckpt_folder = os.path.join(cfg.get('output_folder', './ckpt'), cfg_filename + '_' + str(ts))
    else:
        ckpt_folder = os.path.join(cfg.get('output_folder', './ckpt'), cfg_filename + '_' + str(args.output))
    os.makedirs(ckpt_folder, exist_ok=True)

    tb_writer = SummaryWriter(os.path.join(ckpt_folder, 'logs'))

    rng_generator = fix_random_seed(cfg.get('init_rand_seed', 42), include_cuda=True)

    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    beats_noise = cfg['dataset'].get('beats_noise_std', 0.0)
    balanced_sampling = cfg['loader'].get('balanced_sampling', False)

    train_dataset = make_dataset(
        cfg['dataset_name'], True, cfg['train_split'],
        json_file=cfg['dataset']['json_file'],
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
        beats_noise_std=beats_noise,
    )

    train_loader = make_data_loader(
        train_dataset, True, rng_generator,
        batch_size=cfg['loader']['batch_size'],
        num_workers=cfg['loader']['num_workers'],
        balanced_sampling=balanced_sampling,
    )

    val_dataset = make_dataset(
        cfg['dataset_name'], False, cfg['val_split'],
        json_file=cfg['dataset'].get('val_json_file', cfg['dataset']['json_file']),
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

    print(f"\nTrain samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = make_optimizer(model, cfg['opt'])
    scheduler = make_scheduler(optimizer, cfg['opt'])

    best_final = 0.0
    for epoch in range(1, cfg['opt']['epochs'] + 1):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{cfg['opt']['epochs']}")
        print(f"{'=' * 60}")

        train_losses = train_one_epoch(model, train_loader, optimizer, epoch, tb_writer, cfg)

        if cfg['opt'].get('warmup', False) and epoch <= cfg['opt'].get('warmup_epochs', 5):
            pass
        else:
            if scheduler is not None:
                scheduler.step()

        val_losses = valid_one_epoch(model, val_loader, epoch, tb_writer, cfg)

        final_score = val_losses.get('final', val_losses.get('cba', val_losses['accuracy']))
        is_best = final_score > best_final
        if is_best:
            best_final = final_score
            print(f"  >> New best Final: {best_final:.4f}")

        checkpoint = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_final': best_final,
            'cfg': cfg,
        }
        save_checkpoint(checkpoint, ckpt_folder, is_best, file_name='epoch_{:03d}.pth.tar'.format(epoch))
        torch.save(checkpoint, os.path.join(ckpt_folder, 'latest.pth.tar'))

    print(f"\nTraining complete! Best Final: {best_final:.4f}")
    print(f"Checkpoints saved to: {ckpt_folder}")
    tb_writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--output', '-o', type=str, default='')
    args = parser.parse_args()
    main(args)
