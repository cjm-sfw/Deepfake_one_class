#!/usr/bin/env python3
"""Visualize cosine distribution: test set vs validation set."""

import os, sys, json, argparse
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from libs.core import load_config
from libs.modeling import make_meta_arch


def extract_cos(model, annotations, feat_dir, audio_dir, device, max_samples=3000):
    model.eval()
    sv = model.max_div_factor
    
    v_center = model.video_center.detach().cpu()
    a_center = model.audio_center.detach().cpu()
    v_c = torch.nn.functional.normalize(v_center, dim=0)
    a_c = torch.nn.functional.normalize(a_center, dim=0)
    
    results = []
    n = min(max_samples, len(annotations))
    
    for i in tqdm(range(n), desc="Extract"):
        item = annotations[i]
        vid = item['video_id']
        
        # Video features
        vp = None
        for s in ['train', 'val', 'test']:
            p = os.path.join(feat_dir, s, f'{vid}.npy')
            if os.path.exists(p):
                vp = p; break
        if vp is None:
            continue
        vf = torch.from_numpy(np.load(vp)).float()
        if vf.ndim == 2 and vf.shape[1] == 1024 and vf.shape[0] != 1024:
            vf = vf.T
        
        # Audio features
        ap = None
        for s in ['train', 'val', 'test']:
            p = os.path.join(audio_dir, s, f'{vid}.npy')
            if os.path.exists(p):
                ap = p; break
        has_audio = ap is not None
        if ap:
            af = torch.from_numpy(np.load(ap)).float()
            if af.ndim == 2 and af.shape[1] == 768 and af.shape[0] != 768:
                af = af.T
        else:
            af = torch.zeros(768, 16)
        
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
            v_z = model._run_channel(model.video_backbone, v_pad, v_mask,
                                     model.video_projector, dur).cpu()[0]
            a_z = model._run_channel(model.audio_backbone, a_pad, a_mask,
                                     model.audio_projector, dur).cpu()[0]
            v_z_n = torch.nn.functional.normalize(v_z, dim=0)
            a_z_n = torch.nn.functional.normalize(a_z, dim=0)
            v_cos = float((v_z_n * v_c).sum())
            a_cos = float((a_z_n * a_c).sum())
        
        results.append({
            'v_cos': v_cos,
            'a_cos': a_cos,
            'has_audio': has_audio,
            'visual_label': item.get('visual_label', -1),
            'audio_label': item.get('audio_label', -1),
            'label': item.get('label', -1),
            'video_id': vid,
        })
    
    return results


def plot_distributions(test_results, val_results, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    test_v = np.array([r['v_cos'] for r in test_results])
    test_a = np.array([r['a_cos'] for r in test_results])
    val_v = np.array([r['v_cos'] for r in val_results])
    val_a = np.array([r['a_cos'] for r in val_results])
    
    # Split val by label
    val_labels = np.array([r['visual_label'] for r in val_results])
    val_v_real = np.array([r['v_cos'] for r in val_results if r['visual_label'] == 0])
    val_v_fake = np.array([r['v_cos'] for r in val_results if r['visual_label'] == 1])
    val_a_real = np.array([r['a_cos'] for r in val_results if r['audio_label'] == 0])
    val_a_fake = np.array([r['a_cos'] for r in val_results if r['audio_label'] == 1])
    
    bins = np.linspace(-1.05, 1.05, 41)
    
    # ---- Top-left: Video cos (test) ----
    ax = axes[0, 0]
    ax.hist(test_v, bins=bins, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1.5, label='cos=0.5')
    ax.axvline(x=0.0, color='orange', linestyle=':', linewidth=1.5, label='cos=0')
    ax.set_title(f'Test Set — Video cos(z, c)\nn={len(test_v)}, med={np.median(test_v):.3f}, mean={test_v.mean():.3f}')
    ax.set_xlabel('cos similarity')
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    
    # ---- Top-right: Audio cos (test) ----
    ax = axes[0, 1]
    ax.hist(test_a, bins=bins, color='darkorange', edgecolor='white', alpha=0.8)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1.5, label='cos=0.5')
    ax.axvline(x=0.0, color='steelblue', linestyle=':', linewidth=1.5, label='cos=0')
    ax.set_title(f'Test Set — Audio cos(z, c)\nn={len(test_a)}, med={np.median(test_a):.3f}, mean={test_a.mean():.3f}')
    ax.set_xlabel('cos similarity')
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    
    # ---- Bottom-left: Video cos (val, by label) ----
    ax = axes[1, 0]
    ax.hist(val_v_real, bins=bins, color='green', edgecolor='white', alpha=0.6, label=f'RealVideo (n={len(val_v_real)})')
    ax.hist(val_v_fake, bins=bins, color='red', edgecolor='white', alpha=0.6, label=f'FakeVideo (n={len(val_v_fake)})')
    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='cos=0.5')
    ax.axvline(x=0.0, color='black', linestyle=':', linewidth=1.5, label='cos=0')
    ax.set_title(f'Validation Set — Video cos(z, c) by label\nReal med={np.median(val_v_real):.3f}  Fake med={np.median(val_v_fake):.3f}')
    ax.set_xlabel('cos similarity')
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    
    # ---- Bottom-right: Audio cos (val, by label) ----
    ax = axes[1, 1]
    ax.hist(val_a_real, bins=bins, color='green', edgecolor='white', alpha=0.6, label=f'RealAudio (n={len(val_a_real)})')
    ax.hist(val_a_fake, bins=bins, color='red', edgecolor='white', alpha=0.6, label=f'FakeAudio (n={len(val_a_fake)})')
    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='cos=0.5')
    ax.axvline(x=0.0, color='black', linestyle=':', linewidth=1.5, label='cos=0')
    ax.set_title(f'Validation Set — Audio cos(z, c) by label\nReal med={np.median(val_a_real):.3f}  Fake med={np.median(val_a_fake):.3f}')
    ax.set_xlabel('cos similarity')
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved to {output_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-c', default='configs/cosine_center.yaml')
    p.add_argument('--ckpt', default='ckpt/cosine_center_2026_05_29_06_13_39/model_best.pth.tar')
    p.add_argument('--output', '-o', default='cos_distribution.png')
    p.add_argument('--n-samples', type=int, default=3000)
    args = p.parse_args()
    
    cfg = load_config(args.config)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')
    
    model = make_meta_arch(cfg['model_name'], **cfg['model']).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'], strict=False)
    print(f'Loaded epoch {ckpt.get("epoch", "?")}')
    
    feat_dir = cfg['dataset']['feat_folder']
    audio_dir = cfg['dataset'].get('audio_feat_folder', feat_dir)
    
    # Test set
    with open('data/annotations/mvad_test.json') as f:
        test_ann = json.load(f)
    print(f'Test annotations: {len(test_ann)}')
    test_results = extract_cos(model, test_ann, feat_dir, audio_dir, device, args.n_samples)
    
    # Val set
    with open(cfg['dataset'].get('val_json_file', cfg['dataset']['json_file'])) as f:
        val_ann = json.load(f)
    print(f'Val annotations: {len(val_ann)}')
    val_results = extract_cos(model, val_ann, feat_dir, audio_dir, device, args.n_samples)
    
    output = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', args.output)
    plot_distributions(test_results, val_results, output)
    
    # Print summary stats
    test_v = np.array([r['v_cos'] for r in test_results])
    test_a = np.array([r['a_cos'] for r in test_results])
    val_v_real = np.array([r['v_cos'] for r in val_results if r['visual_label'] == 0])
    val_v_fake = np.array([r['v_cos'] for r in val_results if r['visual_label'] == 1])
    val_a_real = np.array([r['a_cos'] for r in val_results if r['audio_label'] == 0])
    val_a_fake = np.array([r['a_cos'] for r in val_results if r['audio_label'] == 1])
    
    print('\n=== Summary ===')
    print(f'Test  v_cos: >0.5={(test_v>0.5).sum()/len(test_v)*100:.1f}%  ==1.0={(np.abs(test_v-1.0)<1e-5).sum()/len(test_v)*100:.1f}%  <0={(test_v<0).sum()/len(test_v)*100:.1f}%')
    print(f'Test  a_cos: >0.5={(test_a>0.5).sum()/len(test_a)*100:.1f}%  ==1.0={(np.abs(test_a-1.0)<1e-5).sum()/len(test_a)*100:.1f}%  <0={(test_a<0).sum()/len(test_a)*100:.1f}%')
    print(f'Val real-v: >0.5={(val_v_real>0.5).sum()/len(val_v_real)*100:.1f}%  ==1.0={(np.abs(val_v_real-1.0)<1e-5).sum()/len(val_v_real)*100:.1f}%')
    print(f'Val fake-v: >0.5={(val_v_fake>0.5).sum()/len(val_v_fake)*100:.1f}%  ==1.0={(np.abs(val_v_fake-1.0)<1e-5).sum()/len(val_v_fake)*100:.1f}%')
    print(f'Val real-a: >0.5={(val_a_real>0.5).sum()/len(val_a_real)*100:.1f}%  ==1.0={(np.abs(val_a_real-1.0)<1e-5).sum()/len(val_a_real)*100:.1f}%')
    print(f'Val fake-a: >0.5={(val_a_fake>0.5).sum()/len(val_a_fake)*100:.1f}%  ==1.0={(np.abs(val_a_fake-1.0)<1e-5).sum()/len(val_a_fake)*100:.1f}%')


if __name__ == '__main__':
    main()
