#!/usr/bin/env python3
"""Cosine-center calibration + inference.

P(real) = σ(α × (cos(z, c) − β))
cos(z, c) ∈ [-1, 1], target: cos→1 for real, cos→0 for fake.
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
from libs.utils import fix_random_seed, compute_competition_metrics


def prob_cos(cos_val, alpha, beta):
    return 1.0 / (1.0 + np.exp(-alpha * (cos_val - beta)))


def get_centers(model):
    """Detect single-center vs multi-center and return normalized centers."""
    if hasattr(model, 'video_centers'):
        vc = model.video_centers.detach().cpu()  # (K, D)
        ac = model.audio_centers.detach().cpu()
        vc_n = torch.nn.functional.normalize(vc, dim=1)  # (K, D) row-wise norm
        ac_n = torch.nn.functional.normalize(ac, dim=1)
        return vc_n, ac_n, True  # multi-center
    else:
        vc = model.video_center.detach().cpu()  # (D,)
        ac = model.audio_center.detach().cpu()
        vc_n = torch.nn.functional.normalize(vc, dim=0)  # (D,)
        ac_n = torch.nn.functional.normalize(ac, dim=0)
        return vc_n, ac_n, False  # single-center


def compute_cos(z, centers_normed, is_multi):
    """Compute cosine similarity to center(s). Returns (cos_max,) for multi-center."""
    if is_multi:
        cos_all = (z * centers_normed).sum(dim=1)
        cos_max = cos_all.max()
        return float(cos_max)
    else:
        return float((z * centers_normed).sum())


def calibrate_channel(records, modality='video', mode='analytic'):
    """Calibrate per-channel sigmoid P(real) = sigma(alpha * (cos - beta)).

    Modes:
      'analytic': beta=0.5 (cos=0 -> fake), alpha=1/std_real (best for probability calibration)
      'grid':     grid-search alpha,beta maximizing binary (acc+f1) on val
    """
    lk = 'visual_label' if modality == 'video' else 'audio_label'
    ck = 'v_cos' if modality == 'video' else 'a_cos'

    cos_vals = np.array([r[ck] for r in records])
    labels = np.array([r[lk] for r in records])

    real_cos = cos_vals[labels == 0]
    fake_cos = cos_vals[labels == 1]

    if len(real_cos) == 0 or len(fake_cos) == 0:
        return 5.0, 0.0

    med_real = float(np.median(real_cos))
    med_fake = float(np.median(fake_cos))
    std_real = max(float(np.std(real_cos)), 0.01)

    if mode == 'analytic':
        best_a = 1.0 / std_real
        best_b = 0.5
        probs = prob_cos(cos_vals, best_a, best_b)
        pred_real = probs >= 0.5
        TP = (pred_real & (labels == 0)).sum()
        TN = (~pred_real & (labels == 1)).sum()
        acc = (TP + TN) / len(labels)
        print(f"  {modality}: alpha={best_a:.4f} beta={best_b:.4f} (analytic) acc={acc:.4f}")
        print(f"    real cos med={med_real:.4f} std={std_real:.4f} | fake cos med={med_fake:.4f}")
        return best_a, best_b

    # --- grid search ---
    beta_min = max(med_fake - 0.5, -1.0)
    beta_max = min(med_real + 0.3, 1.2)
    betas = np.linspace(beta_min, beta_max, 40)

    base_alpha = 1.0 / std_real
    alphas = np.logspace(np.log10(max(base_alpha * 0.1, 0.5)), np.log10(base_alpha * 10), 30)

    best, best_a, best_b = -1, 5.0, med_real
    for a in alphas:
        for b in betas:
            probs = prob_cos(cos_vals, a, b)
            pred_real = probs >= 0.5
            TP = (pred_real & (labels == 0)).sum()
            TN = (~pred_real & (labels == 1)).sum()
            FP = (pred_real & (labels == 1)).sum()
            FN = (~pred_real & (labels == 0)).sum()

            acc = (TP + TN) / len(labels)
            prec = TP / max(TP + FP, 1)
            rec = TP / max(TP + FN, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            score = 0.5 * acc + 0.5 * f1

            if score > best:
                best, best_a, best_b = score, float(a), float(b)

    print(f"  {modality}: alpha={best_a:.6f} beta={best_b:.4f} score={best:.4f} (grid)")
    print(f"    real cos med={med_real:.4f} std={std_real:.4f} | fake cos med={med_fake:.4f}")
    return best_a, best_b


def sweep_binary_bias(records, av, bv, aa, ba):
    """Sweep binary P(RR) threshold to find optimal binary classification bias.

    Returns best threshold and val metrics.
    """
    v_cos = np.array([r['v_cos'] for r in records])
    a_cos = np.array([r['a_cos'] for r in records])
    labels = np.array([r['label'] for r in records])
    binary_labels = (labels != 0).astype(int)

    pv = prob_cos(v_cos, av, bv)
    pa = prob_cos(a_cos, aa, ba)
    pvf, paf = 1 - pv, 1 - pa
    rr = pv * pa
    ff = pvf * paf
    fr = pvf * pa
    rf = pv * paf
    total = rr + ff + fr + rf
    prr = rr / total

    thresholds = np.linspace(0.05, 0.95, 37)
    best, best_t = -1, 0.5

    print(f"\n{'T':>6}  {'Bin ACC':>8}  {'F1':>8}  {'Score':>8}  {'Pred Real%':>11}")
    print("-" * 48)

    for t in thresholds:
        pred_fake = (prr < t).astype(int)
        TP = ((pred_fake == 1) & (binary_labels == 1)).sum()
        TN = ((pred_fake == 0) & (binary_labels == 0)).sum()
        FP = ((pred_fake == 1) & (binary_labels == 0)).sum()
        FN = ((pred_fake == 0) & (binary_labels == 1)).sum()

        acc = (TP + TN) / len(labels)
        prec = TP / max(TP + FP, 1)
        rec = TP / max(TP + FN, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        score = 0.5 * acc + 0.5 * f1
        pred_real_pct = (prr >= t).sum() / len(prr) * 100

        if score > best:
            best, best_t = score, t

        if abs(t - 0.50) < 0.01 or abs(t - best_t) < 0.001:
            marker = " <--" if abs(t - best_t) < 0.001 else ""
            print(f"{t:6.3f}  {acc:8.4f}  {f1:8.4f}  {score:8.4f}  {pred_real_pct:10.1f}%{marker}")

    print(f"\n  Best binary threshold T={best_t:.3f} (P(RR) >= T -> Real)")
    return best_t, best


def run_calibration(model, device, annotations, feat_dir, audio_dir, n_per_class=2000):
    model.eval()
    print("=" * 50)
    print("Calibrate: P(real) = σ(α × (cos(z, c) − β))")
    print("=" * 50)

    by_class = {0: [], 1: [], 2: [], 3: []}
    for d in annotations:
        l = d['label']
        if l in by_class and len(by_class[l]) < n_per_class:
            by_class[l].append(d)

    samples = []
    for l in range(4):
        samples.extend(by_class[l])
    import random
    random.shuffle(samples)
    print(f"Balanced: {len(samples)} samples")

    v_center_n, a_center_n, is_multi = get_centers(model)
    sv = model.max_div_factor
    records = []

    for item in tqdm(samples, desc="Extract"):
        vid = item['video_id']
        vp = None
        for s in ['val', 'train', 'test']:
            p = os.path.join(feat_dir, s, f'{vid}.npy')
            if os.path.exists(p):
                vp = p
                break
        if vp is None:
            continue

        vf = torch.from_numpy(np.load(vp)).float().to(device)
        if vf.ndim == 2 and vf.shape[1] == 1024 and vf.shape[0] != 1024:
            vf = vf.T

        ap = None
        for s in ['val', 'train', 'test']:
            p = os.path.join(audio_dir, s, f'{vid}.npy')
            if os.path.exists(p):
                ap = p
                break
        af = torch.from_numpy(np.load(ap)).float().to(device) if ap else torch.zeros(768, 16)
        if af.ndim == 2 and af.shape[1] == 768 and af.shape[0] != 768:
            af = af.T

        T = max(vf.shape[1], af.shape[1])
        T_pad = min((max(T, sv) + sv - 1) // sv * sv, model.max_seq_len)
        T_pad = max(T_pad, sv)

        dur = torch.tensor([T * 0.01], device=device)

        v_pad = torch.zeros(1, 1024, T_pad, device=device)
        v_mask = torch.zeros(1, 1, T_pad, device=device)
        Lv = min(vf.shape[1], T_pad)
        v_pad[0, :, :Lv] = vf[:, :Lv]
        v_mask[0, :, :Lv] = 1.0

        a_pad = torch.zeros(1, 768, T_pad, device=device)
        a_mask = torch.zeros(1, 1, T_pad, device=device)
        La = min(af.shape[1], T_pad)
        a_pad[0, :, :La] = af[:, :La]
        a_mask[0, :, :La] = 1.0

        with torch.no_grad():
            v_z = model._run_channel(model.video_backbone, v_pad, v_mask,
                                     model.video_projector, dur).cpu()[0]
            a_z = model._run_channel(model.audio_backbone, a_pad, a_mask,
                                     model.audio_projector, dur).cpu()[0]

            v_z = torch.nn.functional.normalize(v_z, dim=0)
            a_z = torch.nn.functional.normalize(a_z, dim=0)
            v_cos = compute_cos(v_z, v_center_n, is_multi)
            a_cos = compute_cos(a_z, a_center_n, is_multi)
            records.append({
                'visual_label': item['visual_label'],
                'audio_label': item['audio_label'],
                'label': item['label'],
                'v_cos': v_cos,
                'a_cos': a_cos,
            })

    calib_mode = 'analytic'
    av, bv = calibrate_channel(records, 'video', mode=calib_mode)
    aa, ba = calibrate_channel(records, 'audio', mode=calib_mode)

    vd = np.array([r['v_cos'] for r in records])
    ad = np.array([r['a_cos'] for r in records])
    lb = np.array([r['label'] for r in records])
    pv = prob_cos(vd, av, bv)
    pa = prob_cos(ad, aa, ba)
    pvf, paf = 1 - pv, 1 - pa
    rr, ff, fr, rf = pv * pa, pvf * paf, pvf * pa, pv * paf
    tot = rr + ff + fr + rf
    probs = np.stack([rr / tot, fr / tot, rf / tot, ff / tot], axis=1)
    m = compute_competition_metrics(lb, probs)
    print(f"\nCalibrated Val (analytic, no bin bias):")
    print(f"  4C={m['score_4c']:.4f} Bin={m['score_bin']:.4f} Final={m['final']:.4f}")
    print(f"  --alpha-v {av:.6f} --beta-v {bv:.4f} --alpha-a {aa:.6f} --beta-a {ba:.4f}")

    best_t, best_bin = sweep_binary_bias(records, av, bv, aa, ba)
    print(f"\nCopy-paste inference command:")
    print(f"  python tools/infer_cosine.py -c configs/cosine_center.yaml --ckpt CKPT \\")
    print(f"    --alpha-v {av:.4f} --beta-v {bv:.4f} --alpha-a {aa:.4f} --beta-a {ba:.4f} \\")
    print(f"    --bin-threshold {best_t:.3f} -o submissions_xxx/")
    return av, bv, aa, ba, best_t


def infer(model, loader, ann, device, output_dir, av, bv, aa, ba, bin_threshold=0.5):
    model.eval()
    v_center_n, a_center_n, is_multi = get_centers(model)
    sv = model.max_div_factor
    results = []

    with torch.no_grad():
        for video_list in tqdm(loader, desc="Infer"):
            v = video_list[0]
            dur = torch.tensor([v.get('duration_sec', 0.0)]).to(device)
            T = max(v['video_feats'].shape[1], v['audio_feats'].shape[1])
            T_pad = min((max(T, sv) + sv - 1) // sv * sv, model.max_seq_len)
            T_pad = max(T_pad, sv)

            v_pad, v_mask = model._pad_features([v['video_feats']], T_pad)
            a_pad, a_mask = model._pad_features([v['audio_feats']], T_pad)

            v_z = model._run_channel(model.video_backbone, v_pad, v_mask,
                                     model.video_projector, dur).cpu()[0]
            a_z = model._run_channel(model.audio_backbone, a_pad, a_mask,
                                     model.audio_projector, dur).cpu()[0]

            v_z = torch.nn.functional.normalize(v_z, dim=0)
            a_z = torch.nn.functional.normalize(a_z, dim=0)
            v_cos = compute_cos(v_z, v_center_n, is_multi)
            a_cos = compute_cos(a_z, a_center_n, is_multi)

            pvr = prob_cos(v_cos, av, bv)
            par = prob_cos(a_cos, aa, ba) if v.get('has_audio', True) else 0.5
            pvf, paf = 1 - pvr, 1 - par
            rr, ff, fr, rf = pvr * par, pvf * paf, pvf * par, pvr * paf
            t = rr + ff + fr + rf
            vid = v['video_id']
            vf_name = str(vid)
            if vid < len(ann):
                vf_name = ann[vid].get('video_file', str(vid))

            prob_rr = float(rr / t)
            prob_ff = float(ff / t)
            prob_fr = float(fr / t)
            prob_rf = float(rf / t)

            # Binary output with optional threshold bias:
            # If bin_threshold > 0.5, scale down P(RR) values below threshold
            if prob_rr >= bin_threshold:
                bin_real = prob_rr
            else:
                bin_real = prob_rr * (0.5 / bin_threshold)
            bin_fake = 1.0 - bin_real

            results.append({
                'video_file': vf_name,
                'prob_real': bin_real,
                'prob_forged': bin_fake,
                'prob_rr': prob_rr,
                'prob_ff': prob_ff,
                'prob_fr': prob_fr,
                'prob_rf': prob_rf,
            })

    os.makedirs(output_dir, exist_ok=True)

    # binary.txt: 0=Real, 1=Fake
    with open(os.path.join(output_dir, 'binary.txt'), 'w') as f:
        f.write('video_path,0_pred,1_pred\n')
        for r in results:
            f.write(f"{r['video_file']} {r['prob_real']:.4f} {r['prob_forged']:.4f}\n")
    print(f"  {os.path.join(output_dir, 'binary.txt')} ({len(results)} lines) [threshold={bin_threshold:.3f}]")

    # four_class.txt: 0=RR, 1=FF, 2=FR, 3=RF
    with open(os.path.join(output_dir, 'four_class.txt'), 'w') as f:
        f.write('video_path,0_pred,1_pred,2_pred,3_pred\n')
        for r in results:
            f.write(f"{r['video_file']} {r['prob_rr']:.4f} {r['prob_ff']:.4f} {r['prob_fr']:.4f} {r['prob_rf']:.4f}\n")
    print(f"  {os.path.join(output_dir, 'four_class.txt')} ({len(results)} lines)")

    # Print prediction stats
    pred_real = sum(1 for r in results if r['prob_real'] >= 0.5)
    pred_rr = sum(1 for r in results if r['prob_rr'] >= max(r['prob_ff'], r['prob_fr'], r['prob_rf']))
    pred_ff = sum(1 for r in results if r['prob_ff'] >= max(r['prob_rr'], r['prob_fr'], r['prob_rf']))
    pred_fr = sum(1 for r in results if r['prob_fr'] >= max(r['prob_rr'], r['prob_ff'], r['prob_rf']))
    pred_rf = sum(1 for r in results if r['prob_rf'] >= max(r['prob_rr'], r['prob_ff'], r['prob_fr']))
    N = len(results)
    print(f"  Binary Real: {pred_real}/{N} ({100*pred_real/N:.1f}%)")
    print(f"  4-Class: RR={pred_rr}({100*pred_rr/N:.1f}%) FF={pred_ff}({100*pred_ff/N:.1f}%) FR={pred_fr}({100*pred_fr/N:.1f}%) RF={pred_rf}({100*pred_rf/N:.1f}%)")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-c', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--alpha-v', type=float)
    p.add_argument('--beta-v', type=float)
    p.add_argument('--alpha-a', type=float)
    p.add_argument('--beta-a', type=float)
    p.add_argument('--bin-threshold', type=float, default=0.5,
                   help='Binary P(Real) threshold for binary.txt (sweep 0.05-0.95)')
    p.add_argument('--n-calib', type=int, default=2000,
                   help='Samples per class for calibration')
    p.add_argument('--test-json')
    p.add_argument('--val-json')
    p.add_argument('--feat-folder')
    p.add_argument('--audio-feat-folder')
    p.add_argument('--output-dir', '-o', default='submissions_cosine')
    args = p.parse_args()

    cfg = load_config(args.config)
    fix_random_seed(42)
    device = torch.device(cfg['devices'][0] if torch.cuda.is_available() else 'cpu')

    model = make_meta_arch(cfg['model_name'], **cfg['model']).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'], strict=False)
    print(f"Loaded epoch {ckpt.get('epoch', '?')}")

    if args.calibrate:
        val_json = args.val_json or cfg['dataset'].get('val_json_file', 'data/annotations/mvad_val.json')
        with open(val_json) as f:
            annotations = json.load(f)

        feat_dir = args.feat_folder or 'data/features'
        audio_dir = args.audio_feat_folder or 'data/audio_features'

        run_calibration(model, device, annotations, feat_dir, audio_dir, n_per_class=args.n_calib)
    else:
        if args.alpha_v is None:
            print("ERROR: --calibrate first")
            sys.exit(1)

        test_json = args.test_json or 'data/annotations/mvad_test.json'
        with open(test_json) as f:
            ann = json.load(f)

        fdir = args.feat_folder or cfg['dataset']['feat_folder']
        adir = args.audio_feat_folder or cfg['dataset'].get('audio_feat_folder')
        ds = make_dataset(cfg['dataset_name'], False, 'test', json_file=test_json,
                          feat_folder=fdir, audio_feat_folder=adir,
                          input_dim=cfg['dataset']['input_dim'],
                          audio_input_dim=cfg['dataset']['audio_input_dim'],
                          num_classes=cfg['dataset']['num_classes'],
                          max_seq_len=cfg['dataset']['max_seq_len'],
                          trunc_thresh=cfg['dataset']['trunc_thresh'])
        dl = make_data_loader(ds, False, None, batch_size=1, num_workers=4)
        infer(model, dl, ann, device, args.output_dir,
              args.alpha_v, args.beta_v, args.alpha_a, args.beta_a,
              bin_threshold=args.bin_threshold)
