#!/usr/bin/env python3
"""Statistical analysis and visualization of logistic-calibrated epoch 5 submissions."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from collections import Counter
from scipy.stats import gaussian_kde
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NAMES = ['RR', 'FF', 'FR', 'RF']
CLASS_COLORS = ['#1f77b4', '#d62728', '#ff7f0e', '#2ca02c']


def load_submission(path):
    lines = open(path).readlines()
    data = []
    for line in lines[1:]:
        parts = line.strip().split()
        data.append([float(x) for x in parts[1:]])
    return np.array(data)


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = load_submission(os.path.join(base, 'submissions_cosine_v3_ep005_logistic/four_class.txt'))
    nonlog = load_submission(os.path.join(base, 'submissions_cosine_v3_ep005/four_class.txt'))

    preds_l = np.argmax(log, axis=1)
    preds_n = np.argmax(nonlog, axis=1)
    conf_l = np.max(log, axis=1)
    conf_n = np.max(nonlog, axis=1)

    rr_l, ff_l, fr_l, rf_l = log[:, 0], log[:, 1], log[:, 2], log[:, 3]
    rr_n, ff_n, fr_n, rf_n = nonlog[:, 0], nonlog[:, 1], nonlog[:, 2], nonlog[:, 3]

    top2_l = np.sort(log, axis=1)[:, -2]
    top2_n = np.sort(nonlog, axis=1)[:, -2]
    margin_l = conf_l - top2_l
    margin_n = conf_n - top2_n
    N = log.shape[0]

    output_dir = os.path.join(base, 'visualizations')
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(28, 22))
    outer = GridSpec(4, 1, figure=fig, hspace=0.25, height_ratios=[1, 1, 1, 0.8])

    # ═══════════════════════════════════════════════════════════════════
    # ROW 0: Class distribution + Binary P(RR) + Margin boxplot
    # ═══════════════════════════════════════════════════════════════════
    row0 = GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.10)

    # --- Class distribution ---
    ax_cls = fig.add_subplot(row0[0, 0:2])
    x = np.arange(4); w = 0.32
    pct_l = [100 * (preds_l == i).sum() / N for i in range(4)]
    pct_n = [100 * (preds_n == i).sum() / N for i in range(4)]
    ax_cls.bar(x - w/2, pct_l, w, color=CLASS_COLORS, alpha=0.9, edgecolor='black', linewidth=0.5, label='Logistic')
    ax_cls.bar(x + w/2, pct_n, w, color=CLASS_COLORS, alpha=0.25, edgecolor='black', linewidth=0.5,
               label='σ(5cos)', hatch='//')
    for i in range(4):
        ax_cls.text(x[i]-w/2, pct_l[i]+0.4, f'{pct_l[i]:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax_cls.text(x[i]+w/2, pct_n[i]+0.4, f'{pct_n[i]:.1f}%', ha='center', va='bottom', fontsize=7.5)
    ax_cls.set_xticks(x); ax_cls.set_xticklabels(NAMES, fontsize=10)
    ax_cls.set_ylabel('Percentage of test samples', fontsize=9)
    ax_cls.set_title('Predicted 4-Class Distribution', fontsize=11, fontweight='bold')
    ax_cls.legend(fontsize=7.5, loc='upper right')
    ax_cls.grid(axis='y', alpha=0.3)

    # --- Binary P(RR) histogram ---
    ax_bin = fig.add_subplot(row0[0, 2])
    bins = np.linspace(0, 1, 61)
    ax_bin.hist(np.clip(rr_l, 0, 1), bins=bins, alpha=0.75, color='#1f77b4', edgecolor='#1f77b4', linewidth=0.2,
                label='Logistic', density=True)
    ax_bin.hist(np.clip(rr_n, 0, 1), bins=bins, alpha=0.4, color='#d62728', edgecolor='#d62728', linewidth=0.2,
                label='σ(5cos)', density=True)
    ax_bin.axvline(0.5, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
    ax_bin.set_xlabel('P(RR)', fontsize=9); ax_bin.set_ylabel('Density', fontsize=9)
    ax_bin.set_title('Binary P(RR) Distribution', fontsize=11, fontweight='bold')
    ax_bin.legend(fontsize=7.5)

    # --- Argmax margin boxplot ---
    ax_mgn = fig.add_subplot(row0[0, 3:])
    md_l = [margin_l[preds_l == i] for i in range(4)]
    md_n = [margin_n[preds_n == i] for i in range(4)]
    bp1 = ax_mgn.boxplot(md_l, positions=np.arange(4)-0.17, widths=0.28, patch_artist=True,
                         boxprops=dict(facecolor='#1f77b4', alpha=0.7),
                         medianprops=dict(color='darkblue', linewidth=1.5),
                         flierprops=dict(marker='.', markersize=1.5, alpha=0.4))
    bp2 = ax_mgn.boxplot(md_n, positions=np.arange(4)+0.17, widths=0.28, patch_artist=True,
                         boxprops=dict(facecolor='#d62728', alpha=0.3, hatch='//'),
                         medianprops=dict(color='darkred', linewidth=1.5),
                         flierprops=dict(marker='.', markersize=1.5, alpha=0.4))
    ax_mgn.set_xticks(np.arange(4)); ax_mgn.set_xticklabels(NAMES, fontsize=10)
    ax_mgn.set_ylabel('P(top1)−P(top2)', fontsize=9)
    ax_mgn.set_title('Argmax Margin by Predicted Class', fontsize=11, fontweight='bold')
    ax_mgn.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Logistic', 'σ(5cos)'], fontsize=7.5, loc='upper left')
    ax_mgn.grid(axis='y', alpha=0.3)
    ax_mgn.axhline(0.05, color='gray', linestyle=':', linewidth=0.7)

    # ═══════════════════════════════════════════════════════════════════
    # ROW 1: Per-class KDE comparison (4 subplots)
    # ═══════════════════════════════════════════════════════════════════
    row1 = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.15)

    for i, name in enumerate(NAMES):
        ax = fig.add_subplot(row1[0, i])
        lcol = log[:, i]; ncol = nonlog[:, i]
        xs = np.linspace(0.001, 0.999, 400)
        try:
            kde_l = gaussian_kde(np.clip(lcol, 0.001, 0.999), bw_method=0.04)
            ax.plot(xs, kde_l(xs), color=CLASS_COLORS[i], linewidth=2.2, label='Logistic')
            ax.fill_between(xs, 0, kde_l(xs), color=CLASS_COLORS[i], alpha=0.12)
        except: pass
        try:
            kde_n = gaussian_kde(np.clip(ncol, 0.001, 0.999), bw_method=0.04)
            ax.plot(xs, kde_n(xs), color='gray', linewidth=1.4, linestyle='--', label='σ(5cos)')
            ax.fill_between(xs, 0, kde_n(xs), color='gray', alpha=0.06)
        except: pass
        ax.axvline(0.5, color='k', linestyle=':', linewidth=0.6, alpha=0.35)
        ax.set_xlabel(f'P({name})', fontsize=9)
        ax.set_ylabel('Density', fontsize=9)
        ax.set_title(f'P({name}) Distribution', fontsize=10, fontweight='bold', color=CLASS_COLORS[i])
        ax.legend(fontsize=7, loc='upper left')
        ax.set_xlim(0, 1)

    # ═══════════════════════════════════════════════════════════════════
    # ROW 2: Confidence distributions + P(RR) scatter
    # ═══════════════════════════════════════════════════════════════════
    row2 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.15)

    # Confidence histogram: logistic
    ax_c1 = fig.add_subplot(row2[0, 0])
    for i, name in enumerate(NAMES):
        m = preds_l == i
        if m.sum() > 0:
            ax_c1.hist(conf_l[m], bins=35, alpha=0.55, color=CLASS_COLORS[i], histtype='stepfilled',
                       linewidth=0.4, label=f'{name} (n={m.sum()})', density=True)
    ax_c1.set_xlabel('Max probability', fontsize=9); ax_c1.set_ylabel('Density', fontsize=9)
    ax_c1.set_title('Logistic Confidence by Class', fontsize=10, fontweight='bold')
    ax_c1.legend(fontsize=7, ncol=2); ax_c1.set_xlim(0.85, 1.01)

    # Confidence histogram: non-logistic
    ax_c2 = fig.add_subplot(row2[0, 1])
    for i, name in enumerate(NAMES):
        m = preds_n == i
        if m.sum() > 0:
            ax_c2.hist(conf_n[m], bins=35, alpha=0.55, color=CLASS_COLORS[i], histtype='stepfilled',
                       linewidth=0.4, label=f'{name} (n={m.sum()})', density=True)
    ax_c2.set_xlabel('Max probability', fontsize=9); ax_c2.set_ylabel('Density', fontsize=9)
    ax_c2.set_title('σ(5cos) Confidence by Class', fontsize=10, fontweight='bold')
    ax_c2.legend(fontsize=7, ncol=2); ax_c2.set_xlim(0.2, 1.01)

    # P(RR) quantile vs quantile
    ax_q = fig.add_subplot(row2[0, 2])
    qs = np.linspace(0, 1, 201)
    ql = np.quantile(rr_l, qs); qn = np.quantile(rr_n, qs)
    ax_q.plot(qs, ql, color='#1f77b4', linewidth=2.5, label='Logistic')
    ax_q.plot(qs, qn, color='#d62728', linewidth=2, linestyle='--', label='σ(5cos)')
    ax_q.fill_between(qs, ql, qn, alpha=0.12, color='gray')
    ax_q.axhline(0.5, color='k', linestyle=':', linewidth=0.7, alpha=0.4)
    ax_q.set_xlabel('Quantile', fontsize=9); ax_q.set_ylabel('P(RR)', fontsize=9)
    ax_q.set_title('P(RR) Quantile-Quantile', fontsize=10, fontweight='bold')
    ax_q.legend(fontsize=8); ax_q.grid(alpha=0.3)
    ax_q.set_ylim(-0.02, 1.02)

    # ═══════════════════════════════════════════════════════════════════
    # ROW 3: Flip matrix + per-class confidence comparison + summary
    # ═══════════════════════════════════════════════════════════════════
    row3 = GridSpecFromSubplotSpec(1, 7, subplot_spec=outer[3], wspace=0.15)

    # Transition matrix
    ax_fm = fig.add_subplot(row3[0, 0:2])
    flip_mat = np.zeros((4, 4), dtype=int)
    for ni, li in zip(preds_n, preds_l):
        flip_mat[ni, li] += 1
    im = ax_fm.imshow(flip_mat, cmap='YlOrRd', aspect='auto', vmin=0)
    for i in range(4):
        for j in range(4):
            v = flip_mat[i, j]
            ax_fm.text(j, i, str(v), ha='center', va='center',
                       fontsize=9 if v < 1000 else 10,
                       fontweight='bold' if i == j else 'normal',
                       color='white' if v > 800 else 'black')
    ax_fm.set_xticks(range(4)); ax_fm.set_yticks(range(4))
    ax_fm.set_xticklabels(NAMES, fontsize=9); ax_fm.set_yticklabels(NAMES, fontsize=9)
    ax_fm.set_xlabel('Logistic pred', fontsize=9); ax_fm.set_ylabel('σ(5cos) pred', fontsize=9)
    ax_fm.set_title('Transition Matrix', fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax_fm, shrink=0.82, pad=0.02)

    # Per-class mean confidence bar chart
    ax_cc = fig.add_subplot(row3[0, 2:4])
    w2 = 0.32; x2 = np.arange(4)
    means_l = [log[preds_l==i, i].mean() if (preds_l==i).sum()>0 else 0 for i in range(4)]
    means_n = [nonlog[preds_n==i, i].mean() if (preds_n==i).sum()>0 else 0 for i in range(4)]
    medians_l = [np.median(log[preds_l==i, i]) if (preds_l==i).sum()>0 else 0 for i in range(4)]
    medians_n = [np.median(nonlog[preds_n==i, i]) if (preds_n==i).sum()>0 else 0 for i in range(4)]
    ax_cc.bar(x2 - w2/2, medians_l, w2, color=CLASS_COLORS, alpha=0.9, edgecolor='k', linewidth=0.5, label='Logistic')
    ax_cc.bar(x2 + w2/2, medians_n, w2, color=CLASS_COLORS, alpha=0.25, edgecolor='k', linewidth=0.5,
              label='σ(5cos)', hatch='//')
    for i in range(4):
        ax_cc.text(x2[i]-w2/2, medians_l[i]+0.02, f'{medians_l[i]:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
        ax_cc.text(x2[i]+w2/2, medians_n[i]+0.02, f'{medians_n[i]:.3f}', ha='center', va='bottom', fontsize=7)
    ax_cc.set_xticks(x2); ax_cc.set_xticklabels(NAMES, fontsize=10)
    ax_cc.set_ylabel('Median confidence', fontsize=9)
    ax_cc.set_title('Per-Class Median Confidence', fontsize=10, fontweight='bold')
    ax_cc.legend(fontsize=7.5); ax_cc.set_ylim(0, 1.15)
    ax_cc.grid(axis='y', alpha=0.3)

    # Summary text panel
    ax_sm = fig.add_subplot(row3[0, 4:])
    ax_sm.axis('off')
    flip_n = (preds_l != preds_n).sum()
    lines = [
        ("Epoch 5 Logistic Calibration Analysis", 12, True),
        ("", 6, False),
        (f"Test samples: {N:,}", 9, False),
        (f"Predictions flipped: {flip_n:,} ({100*flip_n/N:.1f}%)", 9, False),
        ("", 6, False),
        (f"Binary P(RR) distribution:", 9, True),
        (f"  Logistic:  25th={np.quantile(rr_l,0.25):.4f} 50th={np.median(rr_l):.4f} 75th={np.quantile(rr_l,0.75):.4f}", 8, False),
        (f"  σ(5cos):    25th={np.quantile(rr_n,0.25):.4f} 50th={np.median(rr_n):.4f} 75th={np.quantile(rr_n,0.75):.4f}", 8, False),
        ("", 6, False),
        (f"Confidence (max prob median):", 9, True),
        (f"  Logistic: RR={np.median(conf_l[preds_l==0]):.4f} FF={np.median(conf_l[preds_l==1]):.4f}", 8, False),
        (f"             FR={np.median(conf_l[preds_l==2]):.4f} RF={np.median(conf_l[preds_l==3]):.4f}", 8, False),
        (f"  σ(5cos):   RR={np.median(conf_n[preds_n==0]):.4f} FF={np.median(conf_n[preds_n==1]):.4f}", 8, False),
        (f"             FR={np.median(conf_n[preds_n==2]):.4f} RF={np.median(conf_n[preds_n==3]):.4f}", 8, False),
        ("", 6, False),
        (f"Margin (Ptop1−top2) by class (median):", 9, True),
        (f"  Logistic: RR={np.median(margin_l[preds_l==0]):.4f} FF={np.median(margin_l[preds_l==1]):.4f}", 8, False),
        (f"             FR={np.median(margin_l[preds_l==2]):.4f} RF={np.median(margin_l[preds_l==3]):.4f}", 8, False),
        (f"  σ(5cos):   RR={np.median(margin_n[preds_n==0]):.4f} FF={np.median(margin_n[preds_n==1]):.4f}", 8, False),
        (f"             FR={np.median(margin_n[preds_n==2]):.4f} RF={np.median(margin_n[preds_n==3]):.4f}", 8, False),
        ("", 6, False),
        ("Key: logistic polarizes predictions,", 8.5, True),
        ("collapsing ambiguous probabilities near 0.5", 8.5, True),
        ("to extremes → much higher confidence.", 8.5, True),
    ]
    y = 1.0
    for text, size, bold in lines:
        y -= 0.042
        kw = dict(transform=ax_sm.transAxes, fontsize=size, verticalalignment='top',
                  fontfamily='monospace')
        if bold:
            kw['fontweight'] = 'bold'
        ax_sm.text(0.01, y, text, **kw)

    plt.suptitle('Epoch 5 Logistic Calibration: Test Set Submission Analysis',
                 fontsize=14, fontweight='bold', y=0.997)

    save_path = os.path.join(output_dir, 'logistic_ep5_analysis.png')
    fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == '__main__':
    main()
