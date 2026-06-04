#!/usr/bin/env python3
"""t-SNE visualization of video embeddings by generator — v2 model."""

import os, sys, json, argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from libs.core import load_config
from libs.modeling import make_meta_arch


def extract_embeddings(model, annotations, feat_dir, audio_dir, device,
                       samples_per_gen=100, modality='video'):
    """Extract z embeddings (before normalization) grouped by generator."""
    model.eval()
    sv = model.max_div_factor

    # Group by generator
    by_gen = defaultdict(list)
    for item in annotations:
        gen = item.get('generator', 'unknown')
        by_gen[gen].append(item)

    results = {}
    total_extracted = 0

    for gen, items in tqdm(by_gen.items(), desc=f'Extract {modality}'):
        n_sample = min(samples_per_gen, len(items))
        z_list = []
        labels_list = []
        cos_list = []

        for item in items[:n_sample]:
            vid = item['video_id']
            vp = None
            for s in ['val', 'train', 'test']:
                p = os.path.join(feat_dir, s, f'{vid}.npy')
                if os.path.exists(p):
                    vp = p; break
            if vp is None:
                continue

            vf = torch.from_numpy(np.load(vp)).float()
            if vf.ndim == 2 and vf.shape[1] == 1024 and vf.shape[0] != 1024:
                vf = vf.T

            ap = None
            for s in ['val', 'train', 'test']:
                p = os.path.join(audio_dir, s, f'{vid}.npy')
                if os.path.exists(p):
                    ap = p; break
            af = torch.from_numpy(np.load(ap)).float() if ap else torch.zeros(768, 16)
            if af.ndim == 2 and af.shape[1] == 768 and af.shape[0] != 768:
                af = af.T

            T = max(vf.shape[1], af.shape[1])
            T_pad = min((max(T, sv) + sv - 1) // sv * sv, model.max_seq_len)
            T_pad = max(T_pad, sv)
            dur = torch.tensor([T * 0.01], device=device)

            v_pad = torch.zeros(1, 1024, T_pad, device=device)
            v_mask = torch.zeros(1, 1, T_pad, device=device)
            Lv = min(vf.shape[1], T_pad)
            v_pad[0, :, :Lv] = vf[:, :Lv].to(device)
            v_mask[0, :, :Lv] = 1.0

            a_pad = torch.zeros(1, 768, T_pad, device=device)
            a_mask = torch.zeros(1, 1, T_pad, device=device)
            La = min(af.shape[1], T_pad)
            a_pad[0, :, :La] = af[:, :La].to(device)
            a_mask[0, :, :La] = 1.0

            with torch.no_grad():
                if modality == 'video':
                    z = model._run_channel(model.video_backbone, v_pad, v_mask,
                                           model.video_projector, dur).cpu()[0]
                    z_n = F.normalize(z, dim=0)
                    c_n = F.normalize(model.video_center.detach().cpu(), dim=0)
                else:
                    z = model._run_channel(model.audio_backbone, a_pad, a_mask,
                                           model.audio_projector, dur).cpu()[0]
                    z_n = F.normalize(z, dim=0)
                    c_n = F.normalize(model.audio_center.detach().cpu(), dim=0)

                cos_val = float((z_n * c_n).sum())
                lbl = item.get('visual_label' if modality == 'video' else 'audio_label', -1)

            z_list.append(z.numpy())
            labels_list.append(lbl)
            cos_list.append(cos_val)

        if len(z_list) > 0:
            results[gen] = {
                'z': np.stack(z_list, axis=0),
                'labels': np.array(labels_list),
                'cos': np.array(cos_list),
            }
            total_extracted += len(z_list)

    print(f'Extracted {total_extracted} embeddings from {len(results)} generators')
    return results


def run_tsne(all_z, perplexity=30, random_state=42):
    from sklearn.manifold import TSNE
    print(f'Running t-SNE on {all_z.shape[0]} samples, {all_z.shape[1]} dims...')
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state,
                max_iter=1000, verbose=1)
    z_2d = tsne.fit_transform(all_z)
    return z_2d


def plot_tsne(results, z_2d, output_path, modality='video'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    # Build color map for generators
    gen_names = sorted(results.keys())
    cmap = plt.cm.tab20
    gen_colors = {gen: cmap(i / len(gen_names)) for i, gen in enumerate(gen_names)}

    # Color real generators differently
    real_gens = {'talkvid', 'HarmonySet', 'openvid', 'msrvtt', 'internvid', 'Humo'}
    fake_gens = set(gen_names) - real_gens

    # Compute offsets
    offset = 0
    gen_offsets = {}

    # ── Left: colored by generator ──
    ax = axes[0]
    for gen in gen_names:
        n = results[gen]['z'].shape[0]
        pts = z_2d[offset:offset + n]
        labels = results[gen]['labels']
        cos_vals = results[gen]['cos']

        # Split real/fake within generator (for real audio gen, some might be fake)
        real_pts = pts[labels == 0]
        fake_pts = pts[labels == 1]

        marker = 'o' if gen in real_gens else 's'
        alpha = 0.7

        if len(real_pts) > 0:
            ax.scatter(real_pts[:, 0], real_pts[:, 1], c=[gen_colors[gen]],
                       marker=marker, alpha=alpha, s=20, edgecolors='none',
                       label=f'{gen} (real, n={len(real_pts)})')
        if len(fake_pts) > 0:
            ax.scatter(fake_pts[:, 0], fake_pts[:, 1], c=[gen_colors[gen]],
                       marker=marker, alpha=0.3, s=15, edgecolors='none',
                       label=f'{gen} (fake, n={len(fake_pts)})' if len(real_pts) == 0 else '')

        gen_offsets[gen] = offset
        offset += n

    ax.set_title(f'{modality.upper()} Embeddings — colored by Generator\nv2 model (epoch 14)', fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    ax.legend(fontsize=7, loc='upper left', ncol=2, markerscale=1.5)

    # ── Right: colored by label (real=green, fake=red) ──
    ax = axes[1]
    all_labels = np.concatenate([r['labels'] for r in results.values()])
    real_mask = all_labels == 0
    fake_mask = all_labels == 1

    ax.scatter(z_2d[real_mask, 0], z_2d[real_mask, 1], c='#2E7D32', alpha=0.4,
               s=12, edgecolors='none', label=f'Real (n={real_mask.sum()})')
    ax.scatter(z_2d[fake_mask, 0], z_2d[fake_mask, 1], c='#C62828', alpha=0.4,
               s=12, edgecolors='none', label=f'Fake (n={fake_mask.sum()})')

    ax.set_title(f'{modality.upper()} Embeddings — colored by Label', fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved to {output_path}')

    # Print per-gen cos stats
    print(f'\n=== Per-generator cos stats ({modality}) ===')
    for gen in gen_names:
        cos = results[gen]['cos']
        lbl = results[gen]['labels']
        real_cos = cos[lbl == 0]
        fake_cos = cos[lbl == 1]
        print(f'{gen:15s}: n={len(cos):4d} | real: n={len(real_cos):3d} cos_med={np.median(real_cos) if len(real_cos)>0 else 0:+.3f} | fake: n={len(fake_cos):3d} cos_med={np.median(fake_cos) if len(fake_cos)>0 else 0:+.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-c', default='configs/cosine_center.yaml')
    p.add_argument('--ckpt', default='ckpt/cosine_center_2026_05_29_06_13_39/model_best.pth.tar')
    p.add_argument('--output', '-o', default='tsne_v2_video.png')
    p.add_argument('--modality', default='video', choices=['video', 'audio'])
    p.add_argument('--samples-per-gen', type=int, default=100)
    p.add_argument('--perplexity', type=int, default=30)
    args = p.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')

    model = make_meta_arch(cfg['model_name'], **cfg['model']).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'], strict=False)
    print(f'Loaded v2 model — epoch {ckpt.get("epoch", "?")}')

    feat_dir = cfg['dataset']['feat_folder']
    audio_dir = cfg['dataset'].get('audio_feat_folder')

    with open(cfg['dataset'].get('val_json_file', cfg['dataset']['json_file'])) as f:
        val_ann = json.load(f)
    print(f'Val annotations: {len(val_ann)}')

    results = extract_embeddings(model, val_ann, feat_dir, audio_dir, device,
                                 samples_per_gen=args.samples_per_gen,
                                 modality=args.modality)

    all_z = np.concatenate([r['z'] for r in results.values()], axis=0)
    z_2d = run_tsne(all_z, perplexity=args.perplexity)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', args.output)
    plot_tsne(results, z_2d, out, args.modality)


if __name__ == '__main__':
    main()
