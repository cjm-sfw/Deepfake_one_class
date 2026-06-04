#!/usr/bin/env python3
"""
Visualize sample distances to the learned "real center" in metric space.

For each sample, computes:
  - video_dist = ||video_z - video_center||²
  - audio_dist = ||audio_z - audio_center||²

Groups by generator and label, producing:
  1. Boxplot: distance distribution per generator (color by real/fake)
  2. Histogram: distance distribution by class (RR/FR/RF/FF)
  3. Scatter: video_dist vs audio_dist, colored by label

Usage:
    python tools/visualize_distances.py \
        --config configs/one_class.yaml \
        --ckpt ckpt/one_class_xxx/model_best.pth.tar \
        --split val \
        --max-samples 3000
"""

import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed


def extract_embeddings(model, data_loader, annotations, device, max_samples=0):
    """Run model inference and collect embedding vectors + distances to center."""
    model.eval()

    video_center = model.video_sad.center.detach().cpu().numpy()
    audio_center = model.audio_sad.center.detach().cpu().numpy()

    records = []
    n_processed = 0

    with torch.no_grad():
        for video_list in tqdm(data_loader, desc="Extracting"):
            if max_samples > 0 and n_processed >= max_samples:
                break

            # Patch model to also return embeddings (monkey-patch forward temporarily)
            v = video_list[0]
            video_id = v['video_id']

            ann = annotations[video_id] if video_id < len(annotations) else None
            generator = ann.get('generator', 'unknown') if ann else 'unknown'
            category = ann.get('category', 'unknown') if ann else 'unknown'

            output = model(video_list)
            vp = output['video_real_prob']
            ap = output['audio_real_prob']
            if hasattr(vp, 'item'):
                p_v_real = vp.item()
                p_a_real = ap.item()
            elif hasattr(vp, 'tolist'):
                p_v_real = float(vp.tolist()[0]) if vp.ndim > 0 else float(vp.tolist())
                p_a_real = float(ap.tolist()[0]) if ap.ndim > 0 else float(ap.tolist())

            # Recompute embeddings by running individual components
            dur_dev = torch.tensor([v.get('duration_sec', 0.0)]).to(device)
            v_feats = v['video_feats'].unsqueeze(0).to(device)
            a_feats = v['audio_feats'].unsqueeze(0).to(device)

            T_v = v_feats.shape[2]
            sv = model.max_div_factor
            T_v_pad = max(T_v, sv) if T_v < model.max_seq_len else T_v
            T_v_pad = (T_v_pad + sv - 1) // sv * sv

            v_padded, v_mask = model._pad_features([v['video_feats']], T_v_pad)
            a_padded, a_mask = model._pad_features([v['audio_feats']], T_v_pad)

            v_with_dur = model.duration_channel(v_padded, dur_dev)
            a_with_dur = model.duration_channel(a_padded, dur_dev)

            out_feats_v, out_masks_v = model.video_backbone(v_with_dur, v_mask)
            v_emb = model._pool_features(out_feats_v[0], out_masks_v[0], model.video_pool)
            video_z = model.video_projector(v_emb).detach().cpu().numpy()[0]

            out_feats_a, out_masks_a = model.audio_backbone(a_with_dur, a_mask)
            a_emb = model._pool_features(out_feats_a[0], out_masks_a[0], model.audio_pool)
            audio_z = model.audio_projector(a_emb).detach().cpu().numpy()[0]

            v_dist = float(np.sum((video_z - video_center) ** 2))
            a_dist = float(np.sum((audio_z - audio_center) ** 2))

            records.append({
                'video_id': video_id,
                'generator': generator,
                'category': category,
                'label': v['label'],
                'visual_label': v.get('visual_label', -1),
                'audio_label': v.get('audio_label', -1),
                'p_video_real': p_v_real,
                'p_audio_real': p_a_real,
                'video_dist': v_dist,
                'audio_dist': a_dist,
                'duration_sec': v.get('duration_sec', 0.0),
            })
            n_processed += 1

    return records, video_center, audio_center


def plot_results(records, output_dir, split_name):
    """Generate visualization plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available, skipping plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    label_names = ['RR', 'FR', 'RF', 'FF']
    colors = {0: '#2ecc71', 1: '#e74c3c', 2: '#f39c12', 3: '#9b59b6'}

    v_dists = np.array([r['video_dist'] for r in records])
    a_dists = np.array([r['audio_dist'] for r in records])
    labels = np.array([r['label'] for r in records])
    vis_labels = np.array([r['visual_label'] for r in records])
    aud_labels = np.array([r['audio_label'] for r in records])
    generators = [r['generator'] for r in records]

    # ── Figure 1: Boxplot by generator (video distance) ──
    gen_list = sorted(set(generators))
    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(gen_list) * 0.8), 8))

    for ax_idx, (dist_key, title, lbl_arr) in enumerate([
        ('video_dist', 'Video Embedding Distance to Real Center', vis_labels),
        ('audio_dist', 'Audio Embedding Distance to Real Center', aud_labels),
    ]):
        ax = axes[ax_idx]
        gen_data = defaultdict(list)
        gen_colors = []
        for r in records:
            gen_data[r['generator']].append(r[dist_key])

        positions = []
        bp_data = []
        bp_colors = []
        gen_labels = []

        for gi, gen in enumerate(gen_list):
            if len(gen_data[gen]) > 0:
                dists = gen_data[gen]
                positions.append(gi)
                bp_data.append(dists)
                gen_labels.append(f'{gen}\n(n={len(dists)})')

                # Color by whether generator has mostly real or fake vis/aud labels
                gen_labels_filtered = [r for r in records if r['generator'] == gen]
                mean_label = np.mean([{'video_dist': r['visual_label'], 'audio_dist': r['audio_label']}[dist_key]
                                     for r in gen_labels_filtered])
                bp_colors.append('#e74c3c' if mean_label > 0.5 else '#2ecc71')

        bp = ax.boxplot(bp_data, positions=positions, patch_artist=True, widths=0.6,
                        showfliers=False, showmeans=True, meanprops={'marker': 'D', 'markerfacecolor': 'black'})
        for patch, clr in zip(bp['boxes'], bp_colors):
            patch.set_facecolor(clr)
            patch.set_alpha(0.6)

        ax.set_xticks(positions)
        ax.set_xticklabels(gen_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Squared L2 Distance')
        ax.set_title(f'{title}\n(Green=mostly real, Red=mostly fake)')
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'distance_by_generator_{split_name}.png'), dpi=150)
    plt.close()
    print(f"  -> distance_by_generator_{split_name}.png")

    # ── Figure 2: Histogram by class ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax_idx, (dist_key, title) in enumerate([
        ('video_dist', 'Video Distance Distribution'),
        ('audio_dist', 'Audio Distance Distribution'),
    ]):
        ax = axes[ax_idx]
        for lbl in range(4):
            mask = labels == lbl
            if mask.sum() > 0:
                dists = np.array([r[dist_key] for r, m in zip(records, mask) if m])
                ax.hist(dists, bins=50, alpha=0.5, label=label_names[lbl], color=colors[lbl], density=True)
        ax.set_xlabel('Squared L2 Distance')
        ax.set_ylabel('Density')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'distance_histogram_{split_name}.png'), dpi=150)
    plt.close()
    print(f"  -> distance_histogram_{split_name}.png")

    # ── Figure 3: Scatter video_dist vs audio_dist ──
    fig, ax = plt.subplots(figsize=(10, 8))
    for lbl in range(4):
        mask = labels == lbl
        if mask.sum() > 0:
            ax.scatter(v_dists[mask], a_dists[mask], c=colors[lbl], label=label_names[lbl],
                      alpha=0.5, s=10, edgecolors='none')

    ax.set_xlabel('Video Distance to Center')
    ax.set_ylabel('Audio Distance to Center')
    ax.set_title(f'Video vs Audio Distance (colored by 4-class label) [{split_name}]')
    ax.legend()
    ax.grid(alpha=0.3)

    # Draw quadrant lines at median
    ax.axvline(np.median(v_dists), color='gray', linestyle='--', alpha=0.5, label=f'median_v={np.median(v_dists):.1f}')
    ax.axhline(np.median(a_dists), color='gray', linestyle='--', alpha=0.5, label=f'median_a={np.median(a_dists):.1f}')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'distance_scatter_{split_name}.png'), dpi=150)
    plt.close()
    print(f"  -> distance_scatter_{split_name}.png")


def print_stats(records):
    """Print distance statistics grouped by class and visual/audio label."""
    label_names = ['RR', 'FR', 'RF', 'FF']

    print(f"\n{'='*70}")
    print(f"Distance Statistics ({len(records)} samples)")
    print(f"{'='*70}")

    for key, title in [('video_dist', 'Video'), ('audio_dist', 'Audio')]:
        print(f"\n── {title} Distance ──")
        print(f"  {'Class':<6} {'n':>6} {'mean':>8} {'std':>8} {'min':>8} {'median':>8} {'max':>8}")
        print(f"  {'-'*55}")
        for lbl in range(4):
            dists = np.array([r[key] for r in records if r['label'] == lbl])
            if len(dists) > 0:
                print(f"  {label_names[lbl]:<6} {len(dists):>6} {dists.mean():>8.2f} {dists.std():>8.2f} "
                      f"{dists.min():>8.2f} {np.median(dists):>8.2f} {dists.max():>8.2f}")

        # By visual/audio label
        pos_dists = np.array([r[key] for r in records
                              if (key == 'video_dist' and r['visual_label'] == 1) or
                                 (key == 'audio_dist' and r['audio_label'] == 1)])
        neg_dists = np.array([r[key] for r in records
                              if (key == 'video_dist' and r['visual_label'] == 0) or
                                 (key == 'audio_dist' and r['audio_label'] == 0)])
        label_key = 'visual_label' if key == 'video_dist' else 'audio_label'
        pos_n = sum(1 for r in records if r[label_key] == 1)
        neg_n = sum(1 for r in records if r[label_key] == 0)
        if pos_n > 0:
            print(f"  Fake     {pos_n:>6} {pos_dists.mean():>8.2f} {pos_dists.std():>8.2f} "
                  f"{pos_dists.min():>8.2f} {np.median(pos_dists):>8.2f} {pos_dists.max():>8.2f}")
        if neg_n > 0:
            print(f"  Real     {neg_n:>6} {neg_dists.mean():>8.2f} {neg_dists.std():>8.2f} "
                  f"{neg_dists.min():>8.2f} {np.median(neg_dists):>8.2f} {neg_dists.max():>8.2f}")

    # Separation ratio
    v_pos = np.array([r['video_dist'] for r in records if r['visual_label'] == 1])
    v_neg = np.array([r['video_dist'] for r in records if r['visual_label'] == 0])
    a_pos = np.array([r['audio_dist'] for r in records if r['audio_label'] == 1])
    a_neg = np.array([r['audio_dist'] for r in records if r['audio_label'] == 0])

    if len(v_pos) > 0 and len(v_neg) > 0:
        ratio_v = v_pos.mean() / max(v_neg.mean(), 1e-6)
        print(f"\n  Video separation ratio (fake_mean / real_mean): {ratio_v:.2f}x")
    if len(a_pos) > 0 and len(a_neg) > 0:
        ratio_a = a_pos.mean() / max(a_neg.mean(), 1e-6)
        print(f"  Audio separation ratio (fake_mean / real_mean): {ratio_a:.2f}x")


def main(args):
    cfg = load_config(args.config)
    split = args.split
    json_file = args.annotation or f'data/annotations/mvad_{split}.json'

    fix_random_seed(42, include_cuda=True)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    import json
    with open(json_file) as f:
        annotations = json.load(f)

    dataset = make_dataset(
        cfg['dataset_name'], False, split,
        json_file=json_file,
        feat_folder=args.feat_folder or cfg['dataset']['feat_folder'],
        audio_feat_folder=args.audio_feat_folder or cfg['dataset'].get('audio_feat_folder'),
        input_dim=cfg['dataset']['input_dim'],
        audio_input_dim=cfg['dataset']['audio_input_dim'],
        num_classes=cfg['dataset']['num_classes'],
        max_seq_len=cfg['dataset']['max_seq_len'],
        downsample_rate=cfg['dataset']['downsample_rate'],
        trunc_thresh=cfg['dataset']['trunc_thresh'],
        crop_ratio=cfg['dataset'].get('crop_ratio', None),
        file_prefix=cfg['dataset'].get('file_prefix'),
        file_ext=cfg['dataset'].get('file_ext', '.npy'),
        beats_noise_std=0.0,
    )

    data_loader = make_data_loader(dataset, False, None, batch_size=1, num_workers=4)

    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    model = model.to(device)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=False)
    print(f"Loaded epoch {checkpoint.get('epoch', '?')}, best_final={checkpoint.get('best_final', '?'):.4f}")

    # Get center norms
    vc = model.video_sad.center.detach().cpu().numpy()
    ac = model.audio_sad.center.detach().cpu().numpy()
    print(f"Video center L2 norm: {np.linalg.norm(vc):.3f}")
    print(f"Audio center L2 norm: {np.linalg.norm(ac):.3f}")

    records, _, _ = extract_embeddings(model, data_loader, annotations, device, args.max_samples)

    print_stats(records)

    output_dir = args.output_dir or f'visualizations_{split}'
    plot_results(records, output_dir, split)
    print(f"\nPlots saved to: {output_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--annotation', type=str, default=None)
    parser.add_argument('--feat-folder', type=str, default=None)
    parser.add_argument('--audio-feat-folder', type=str, default=None)
    parser.add_argument('--max-samples', type=int, default=0, help='0 = all')
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()
    main(args)
