#!/usr/bin/env python3
"""Detailed flip, margin, and per-class scatter analysis for logistic calibration."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from collections import Counter
from scipy.stats import gaussian_kde

CLASS_COLORS = ['#1f77b4', '#d62728', '#ff7f0e', '#2ca02c']
NAMES = ['RR','FF','FR','RF']

def load_sub(path):
    lines = open(path).readlines()
    data = []
    for l in lines[1:]:
        p = l.strip().split()
        data.append([float(x) for x in p[1:]])
    return np.array(data)

import os
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log = load_sub(os.path.join(base, 'submissions_cosine_v3_ep005_logistic/four_class.txt'))
nonlog = load_sub(os.path.join(base, 'submissions_cosine_v3_ep005/four_class.txt'))
preds_l = np.argmax(log, axis=1)
preds_n = np.argmax(nonlog, axis=1)
N = log.shape[0]

conf_l = np.max(log, axis=1); conf_n = np.max(nonlog, axis=1)
top2_l = np.sort(log, axis=1)[:, -2]; top2_n = np.sort(nonlog, axis=1)[:, -2]
margin_l = conf_l - top2_l; margin_n = conf_n - top2_n
delta_m = margin_l - margin_n

flip_list = [(ni, li) for ni, li in zip(preds_n, preds_l) if ni != li]
flip_counter = Counter(flip_list)
top_flips = flip_counter.most_common(16)
n_flip = sum(flip_counter.values())

fig = plt.figure(figsize=(24, 18))
outer = GridSpec(3, 1, figure=fig, hspace=0.25, height_ratios=[1, 1, 1])

# ═══════════ ROW 0: Flip stats ═══════════
row0 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.15)

# --- Flip counts horizontal bar ---
ax0 = fig.add_subplot(row0[0])
labels = [f'{NAMES[f]}→{NAMES[t]}' for (f, t), _ in top_flips]
counts = [c for _, c in top_flips]
cs = ['#d62728' if t in (1, 3) else '#1f77b4' for (_, t), _ in top_flips]
ax0.barh(range(len(labels)), counts, color=cs, alpha=0.85, edgecolor='k', linewidth=0.5)
ax0.set_yticks(range(len(labels)))
ax0.set_yticklabels(labels, fontsize=8, fontfamily='monospace')
ax0.set_xlabel('Samples', fontsize=9); ax0.invert_yaxis()
ax0.set_title(f'Top Flip Pairs ({n_flip} total flips, {100*n_flip/N:.1f}%)', fontsize=10, fontweight='bold')
for i, c in enumerate(counts):
    ax0.text(c + 5, i, str(c), va='center', fontsize=8)
ax0.grid(axis='x', alpha=0.3)

# --- Net class change ---
ax1 = fig.add_subplot(row0[1])
net = np.zeros(4, dtype=int)
for ni, li in zip(preds_n, preds_l):
    if ni != li:
        net[li] += 1; net[ni] -= 1
for i, v in enumerate(net):
    ax1.bar(i, v, color=CLASS_COLORS[i], alpha=0.85, edgecolor='k', linewidth=0.5)
    ax1.text(i, v + np.sign(v)*20, f'{v:+d}', ha='center', fontsize=9, fontweight='bold')
ax1.axhline(0, color='k', linewidth=0.8)
ax1.set_xticks(range(4)); ax1.set_xticklabels(NAMES, fontsize=10)
ax1.set_ylabel('Net gain (+)', fontsize=9)
ax1.set_title('Net Class Gain/Loss (Logistic ref)', fontsize=10, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# --- Confidence shift ---
ax2 = fig.add_subplot(row0[2])
for i in range(4):
    ml = np.median(log[preds_l==i, i]) if (preds_l==i).sum()>0 else 0
    mn = np.median(nonlog[preds_n==i, i]) if (preds_n==i).sum()>0 else 0
    ax2.plot([mn, ml], [i, i], color=CLASS_COLORS[i], linewidth=3, marker='o', markersize=8,
             markeredgecolor='k', markeredgewidth=0.5, zorder=3)
    lo5 = np.percentile(nonlog[preds_n==i, i], 5) if (preds_n==i).sum()>5 else mn
    hi5 = np.percentile(nonlog[preds_n==i, i], 95) if (preds_n==i).sum()>5 else mn
    lo5l = np.percentile(log[preds_l==i, i], 5) if (preds_l==i).sum()>5 else ml
    hi5l = np.percentile(log[preds_l==i, i], 95) if (preds_l==i).sum()>5 else ml
    ax2.plot([lo5, hi5], [i-0.15, i-0.15], color='gray', linewidth=2)
    ax2.plot([lo5l, hi5l], [i+0.15, i+0.15], color=CLASS_COLORS[i], linewidth=2)
ax2.set_yticks(range(4)); ax2.set_yticklabels(NAMES, fontsize=10)
ax2.set_xlabel('Confidence', fontsize=9)
ax2.set_title('Confidence Shift (median + P5-P95)', fontsize=10, fontweight='bold')
ax2.axvline(0.5, color='k', linestyle=':', linewidth=0.7, alpha=0.4)
ax2.grid(axis='x', alpha=0.3); ax2.set_xlim(0.15, 1.05)

# ═══════════ ROW 1: Per-class scatter ═══════════
row1 = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.15)

for i, name in enumerate(NAMES):
    ax = fig.add_subplot(row1[i])
    xv = nonlog[:, i]; yv = log[:, i]
    xy = np.vstack([xv, yv])
    try:
        z = gaussian_kde(xy)(xy)
        idx = z.argsort()
        ax.scatter(xv[idx[::5]], yv[idx[::5]], c=z[idx[::5]], s=2, alpha=0.4, cmap='viridis', rasterized=True)
    except:
        ax.scatter(xv[::10], yv[::10], s=1, alpha=0.2, color=CLASS_COLORS[i], rasterized=True)
    ax.plot([0, 1], [0, 1], 'gray', linestyle='--', linewidth=0.8, alpha=0.4)
    ax.axhline(0.5, color='k', linestyle=':', linewidth=0.5, alpha=0.25)
    ax.axvline(0.5, color='k', linestyle=':', linewidth=0.5, alpha=0.25)
    ax.set_xlabel(f'σ(5cos) P({name})', fontsize=8)
    ax.set_ylabel(f'Logistic P({name})', fontsize=8)
    ax.set_title(f'P({name})', fontsize=10, fontweight='bold', color=CLASS_COLORS[i])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')

# ═══════════ ROW 2: Margin + Boundary ═══════════
row2 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.15)

# Margin change histogram
ax5 = fig.add_subplot(row2[0])
ax5.hist(delta_m, bins=60, color='#9467bd', alpha=0.75, edgecolor='k', linewidth=0.3, density=True)
ax5.axvline(0, color='k', linestyle='--', linewidth=1)
ax5.set_xlabel('Δ Margin', fontsize=9); ax5.set_ylabel('Density', fontsize=9)
ax5.set_title(f'Margin Change (log − non-log)\nmedian Δ={np.median(delta_m):.3f}', fontsize=10, fontweight='bold')
ax5.grid(axis='y', alpha=0.3)

# Margin change by class
ax6 = fig.add_subplot(row2[1])
for i in range(4):
    m = preds_l == i
    if m.sum() > 0:
        ax6.hist(delta_m[m], bins=35, alpha=0.5, color=CLASS_COLORS[i], histtype='stepfilled',
                 linewidth=0.4, label=f'{NAMES[i]} (n={m.sum()})', density=True)
ax6.axvline(0, color='k', linestyle='--', linewidth=0.8)
ax6.set_xlabel('Δ Margin', fontsize=9); ax6.set_ylabel('Density', fontsize=9)
ax6.set_title('Margin Change by Logistic Class', fontsize=10, fontweight='bold')
ax6.legend(fontsize=7.5)

# Boundary cross analysis
ax7 = fig.add_subplot(row2[2])
# Which samples have any probability in [0.4, 0.6]?
fragile = np.any((nonlog >= 0.4) & (nonlog <= 0.6), axis=1)
n_f = fragile.sum()
f_preds_n = preds_n[fragile]; f_preds_l = preds_l[fragile]
f_flip = (f_preds_n != f_preds_l).sum()

ax7.hist(nonlog[fragile, 0], bins=40, alpha=0.6, color='#d62728', label=f'σ(5cos) (n={n_f})', density=True)
ax7.hist(log[fragile, 0], bins=40, alpha=0.5, color='#1f77b4', label='Logistic', density=True)
ax7.axvline(0.5, color='k', linestyle='--', linewidth=0.8)
ax7.set_xlabel('P(RR)', fontsize=9); ax7.set_ylabel('Density', fontsize=9)
ax7.set_title(f'Fragile Samples: P(RR) Flip\n(n={n_f}, flipped={f_flip} [{100*f_flip/n_f:.0f}%])',
              fontsize=10, fontweight='bold')
ax7.legend(fontsize=8)

plt.suptitle('Epoch 5 Logistic Calibration: Flip & Margin Analysis', fontsize=13, fontweight='bold', y=0.997)
sp = os.path.join(base, 'visualizations/logistic_ep5_flip_detail.png')
fig.savefig(sp, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {sp}")
print(f"Summary: {n_flip} flips ({100*n_flip/N:.1f}%), {n_f} fragile samples, {f_flip} fragile flipped")