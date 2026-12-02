#!/usr/bin/env python3
"""L139: simpler versions of the two L138 motivation figures, drawn from l136_weekly_figs/motivation_rows.json.

M1 Step  : mean over SAPLMA / Streaming / HaMI (Global Mean is far lower everywhere and is left out). Step AUROC vs. steps
           since the latest new error, negatives split into 'error still active' (Prefix_t = 1) and 'already recovered'
           (Prefix_t = 0); dotted reference = before any error.
M2 Prefix: per baseline, unresolved-vs-recovered AUROC over all post-error steps (grey) and within strata of equal
           earlier erroneous steps (colour, mean over strata); chance line at 0.5.  Usage: l139_motivation_figs.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/qwen_a2_lens_20261124/l136_weekly_figs')
rows = json.loads((D / 'motivation_rows.json').read_text())
INK, MUTED, GRID, AX = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#b8b8b8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AX, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y',
                     'grid.color': GRID, 'grid.linewidth': 0.6})
mean = lambda v: float(np.mean([x for x in v if x is not None]))
# M1
keep = [r for r in rows['step'] if r['method'] in ('SAPLMA', 'Streaming', 'HaMI')]
DL = ['1', '2–3', '4–7', '8–15', '≥16']
pre = mean([r['pre'] for r in keep])
carry = [mean([r['carry'][j] for r in keep]) for j in range(5)]; recov = [mean([r['recov'][j] for r in keep]) for j in range(5)]
fig, ax = plt.subplots(figsize=(5.0, 3.2)); x = np.arange(5)
ax.hlines(pre, -0.3, 4.0, color=MUTED, lw=1.2, ls=':'); ax.text(4.15, pre, 'before any error', va='center', color=MUTED, fontsize=8)
ax.plot(x, carry, marker='o', ms=5, lw=2.2, color=ORANGE); ax.text(4.15, carry[-1] - 0.006, 'error still active', va='center', color=ORANGE, fontsize=8)
ax.plot(x, recov, marker='o', ms=5, lw=2.2, color=BLUE, ls='--', mfc='white'); ax.text(4.15, recov[-1] + 0.006, 'already recovered', va='center', color=BLUE, fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(DL); ax.set_xlim(-0.3, 5.6); ax.set_ylim(0.74, 0.92)
ax.set_xlabel('Steps since latest new error'); ax.set_ylabel('Step AUROC')
fig.savefig(D / 'M1_step_simple.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# M2
methods = [m for m in ('SAPLMA', 'Streaming', 'Global Mean', 'ICR', 'LLM-Check') if any(r['method'] == m for r in rows['prefix'])]
pooled = [mean([r['overall'] for r in rows['prefix'] if r['method'] == m]) for m in methods]
matched = [mean([mean(r['strat']) for r in rows['prefix'] if r['method'] == m and any(v is not None for v in r['strat'])]) for m in methods]
fig, ax = plt.subplots(figsize=(5.4, 3.2)); x = np.arange(len(methods)); w = 0.36
b0 = ax.bar(x - w / 2, np.array(pooled) - 0.3, w * 0.92, bottom=0.3, color=GREY, label='all post-error steps')
b1 = ax.bar(x + w / 2, np.array(matched) - 0.3, w * 0.92, bottom=0.3, color=BLUE, label='equal earlier erroneous steps')
for xs, vs in ((x - w / 2, pooled), (x + w / 2, matched)):
    for xi, v in zip(xs, vs): ax.text(xi, v + 0.006, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5, color=INK)
ax.axhline(0.5, color=INK, lw=1); ax.text(len(methods) - 0.45, 0.505, 'chance', va='bottom', ha='right', color=INK, fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(methods); ax.set_ylim(0.3, 0.7); ax.set_ylabel('Prefix AUROC: unresolved vs. recovered')
ax.legend(loc='upper right', fontsize=7.5, frameon=False)
fig.savefig(D / 'M2_prefix_simple.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('pre', round(pre, 3), 'carry', [round(v, 3) for v in carry], 'recov', [round(v, 3) for v in recov]); print(dict(zip(methods, [(round(a, 3), round(b, 3)) for a, b in zip(pooled, matched)])))

# M2 (L140 data, same style as M1)
d2 = json.loads((D / 'prefix_score_lines.json').read_text()); clean, U, R = d2['clean'], d2['U'], d2['R']
CL = ['1–3', '4–15', '16–63', '≥64']
fig, ax = plt.subplots(figsize=(5.0, 3.2)); x = np.arange(4)
ax.hlines(clean, -0.3, 3.0, color=MUTED, lw=1.2, ls=':'); ax.text(3.15, clean, 'before any error', va='center', color=MUTED, fontsize=8)
ax.plot(x, U, marker='o', ms=5, lw=2.2, color=ORANGE); ax.text(3.15, U[-1] + 0.03, 'error still active', va='center', color=ORANGE, fontsize=8)
ax.plot(x, R, marker='o', ms=5, lw=2.2, color=BLUE, ls='--', mfc='white'); ax.text(3.15, R[-1] - 0.03, 'already recovered', va='center', color=BLUE, fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(CL); ax.set_xlim(-0.3, 4.4); ax.set_ylim(0, 1)
ax.set_xlabel('Earlier steps with Prefix = 1'); ax.set_ylabel('Prefix score (percentile)')
fig.savefig(D / 'M2_prefix_score_lines.png', dpi=200, bbox_inches='tight'); plt.close(fig)
