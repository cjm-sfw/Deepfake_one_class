#!/usr/bin/env python3
"""Cosine-aware visualization: PCA on L2-normalized embeddings.

PCA on unit vectors preserves cosine structure because:
  cos(a,b) = a·b  →  PCA's covariance matrix = cosine similarity matrix.

Two views per modality:
  Left:  PCA projection colored by generator
  Right: PCA projection colored by cos(z, c) — the model's decision heatmap
  Overlay: center direction projected into 2D as a red arrow.
"""

import os, sys, json, argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from libs.core import load_config
from libs.modeling import make_meta_arch


def extract_normalized_embeddings(model, annotations, feat_dir, audio_dir, device,
                                   samples_per_gen=100, modality='video'):
    model.eval()
    sv = model.max_div_factor
    by_gen = defaultdict(list)
    for item in annotations:
        gen = item.get('generator', 'unknown')
        by_gen[gen].append(item)

    results = {}
    for gen, items in tqdm(by_gen.items(), desc=f'Extract {modality}'):
        n_sample = min(samples_per_gen, len(items))
        z_list, cos_list, label_list = [], [], []
        for item in items[:n_sample]:
            vid = item['video_id']
            vp = ap = None
            for s in ['val', 'train', 'test']:
                p = os.path.join(feat_dir, s, f'{vid}.npy')
                if os.path.exists(p): vp = p; break
                p = os.path.join(audio_dir, s, f'{vid}.npy')
                if os.path.exists(p): ap = p; break
            if vp is None: continue
            vf = torch.from_numpy(np.load(vp)).float()
            if vf.ndim == 2 and vf.shape[1] == 1024 and vf.shape[0] != 1024: vf = vf.T
            af = torch.from_numpy(np.load(ap)).float() if ap else torch.zeros(768, 16)
            if af.ndim == 2 and af.shape[1] == 768 and af.shape[0] != 768: af = af.T

            T = max(vf.shape[1], af.shape[1])
            T_pad = min((max(T, sv)+sv-1)//sv*sv, model.max_seq_len)
            T_pad = max(T_pad, sv)
            dur = torch.tensor([T*0.01], device=device)
            v_pad = torch.zeros(1, 1024, T_pad, device=device); vm = torch.zeros(1, 1, T_pad, device=device)
            Lv = min(vf.shape[1], T_pad); v_pad[0,:,:Lv] = vf[:,:Lv].to(device); vm[0,:,:Lv] = 1.0
            a_pad = torch.zeros(1, 768, T_pad, device=device); am = torch.zeros(1, 1, T_pad, device=device)
            La = min(af.shape[1], T_pad); a_pad[0,:,:La] = af[:,:La].to(device); am[0,:,:La] = 1.0
            with torch.no_grad():
                if modality == 'video':
                    z = model._run_channel(model.video_backbone, v_pad, vm, model.video_projector, dur).cpu()[0]
                    c_raw = model.video_center.detach().cpu()
                else:
                    z = model._run_channel(model.audio_backbone, a_pad, am, model.audio_projector, dur).cpu()[0]
                    c_raw = model.audio_center.detach().cpu()
                z_n = F.normalize(z, dim=0)
                c_n = F.normalize(c_raw, dim=0)
                cos_val = float((z_n * c_n).sum())
                lbl = item.get('visual_label' if modality == 'video' else 'audio_label', -1)
            z_list.append(z_n.numpy())
            cos_list.append(cos_val)
            label_list.append(lbl)
        if z_list:
            results[gen] = {'z_norm': np.stack(z_list), 'cos': np.array(cos_list), 'labels': np.array(label_list)}
    return results


def plot_pca_cosine(results, center_np, output_path, modality='video'):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    all_z = np.concatenate([r['z_norm'] for r in results.values()], axis=0)
    all_cos = np.concatenate([r['cos'] for r in results.values()])
    all_labels = np.concatenate([r['labels'] for r in results.values()])

    # PCA on normalized vectors → preserves cosine structure
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(all_z)

    # Project center direction into PCA space
    center_2d = pca.transform(center_np.reshape(1, -1))[0]
    center_2d = center_2d / (np.linalg.norm(center_2d) + 1e-8) * 4  # arrow length

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    gen_names = sorted(results.keys())
    cmap = plt.cm.tab20
    gen_colors = {gen: cmap(i / len(gen_names)) for i, gen in enumerate(gen_names)}
    real_gens = {'talkvid', 'HarmonySet', 'openvid', 'msrvtt', 'internvid', 'Humo'}
    fake_gens = set(gen_names) - real_gens

    # Left: by generator
    ax = axes[0]
    offset = 0
    for gen in gen_names:
        n = results[gen]['z_norm'].shape[0]
        pts = z_2d[offset:offset+n]
        lbls = results[gen]['labels']
        real = pts[lbls == 0]; fake = pts[lbls == 1]
        marker = 'o' if gen in real_gens else 's'
        if len(real): ax.scatter(real[:,0], real[:,1], c=[gen_colors[gen]], marker=marker, s=18, edgecolors='none', alpha=0.8, label=f'{gen} (r{len(real)})')
        if len(fake): ax.scatter(fake[:,0], fake[:,1], c=[gen_colors[gen]], marker=marker, s=14, edgecolors='none', alpha=0.3, label=f'{gen} (f{len(fake)})' if len(real)==0 else '')
        offset += n

    # Center arrow
    ax.annotate('', xy=(center_2d[0], center_2d[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='red', lw=3, alpha=0.8))
    ax.text(center_2d[0]*1.1, center_2d[1]*1.1, 'center c', color='red', fontsize=12, fontweight='bold')
    evr = pca.explained_variance_ratio_
    ax.set_title(f'{modality.upper()} PCA on L2-normalized z (cosine metric)\nPC1={evr[0]:.1%} PC2={evr[1]:.1%}\nColored by Generator — red arrow = center direction', fontsize=13, fontweight='bold')
    ax.set_xlabel(f'PC1 ({evr[0]:.1%})'); ax.set_ylabel(f'PC2 ({evr[1]:.1%})')
    ax.legend(fontsize=7, loc='upper left', ncol=2, markerscale=1.3)
    ax.set_aspect('equal')

    # Right: by cos(z, c) heatmap
    ax = axes[1]
    sc = ax.scatter(z_2d[:,0], z_2d[:,1], c=all_cos, cmap='RdYlGn', s=20, edgecolors='none',
                     vmin=-0.2, vmax=1.0, alpha=0.8)
    ax.annotate('', xy=(center_2d[0], center_2d[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='black', lw=3, alpha=0.9))
    ax.text(center_2d[0]*1.1, center_2d[1]*1.1, 'center c', color='black', fontsize=12, fontweight='bold')
    cbar = plt.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label('cos(z, c)', fontsize=11)
    real_pct = (all_cos > 0.5).sum() / len(all_cos) * 100
    ax.set_title(f'{modality.upper()} PCA — colored by cos(z, c)\n>0.5 = {real_pct:.1f}%  median = {np.median(all_cos):.3f}\nGreen = cos→1 (real)  Red = cos<0 (fake)', fontsize=13, fontweight='bold')
    ax.set_xlabel(f'PC1 ({evr[0]:.1%})'); ax.set_ylabel(f'PC2 ({evr[1]:.1%})')
    ax.set_aspect('auto')  # avoid conflict with colorbar layout

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved to {output_path}')
    print(f'PCA explained variance: PC1={evr[0]:.3f} PC2={evr[1]:.3f} total={evr.sum():.3f}')
    if evr[0] > 0.7:
        print(f'⚠ PC1 dominates → most variance is along center direction → collapse confirmed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-c', default='configs/cosine_center.yaml')
    p.add_argument('--ckpt', default='ckpt/cosine_center_2026_05_29_06_13_39/model_best.pth.tar')
    p.add_argument('--output-video', '-ov', default='pca_cosine_v2_video.png')
    p.add_argument('--output-audio', '-oa', default='pca_cosine_v2_audio.png')
    p.add_argument('--samples-per-gen', type=int, default=100)
    args = p.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    model = make_meta_arch(cfg['model_name'], **cfg['model']).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'], strict=False)
    print(f'Loaded epoch {ckpt.get("epoch", "?")}')

    feat_dir = cfg['dataset']['feat_folder']
    audio_dir = cfg['dataset'].get('audio_feat_folder')
    with open(cfg['dataset'].get('val_json_file', cfg['dataset']['json_file'])) as f:
        val_ann = json.load(f)

    for mod, outname in [('video', args.output_video), ('audio', args.output_audio)]:
        results = extract_normalized_embeddings(model, val_ann, feat_dir, audio_dir, device,
                                                 samples_per_gen=args.samples_per_gen,
                                                 modality=mod)
        if mod == 'video':
            c = F.normalize(model.video_center.detach().cpu(), dim=0).numpy()
        else:
            c = F.normalize(model.audio_center.detach().cpu(), dim=0).numpy()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', outname)
        plot_pca_cosine(results, c, out, mod)


if __name__ == '__main__':
    main()
