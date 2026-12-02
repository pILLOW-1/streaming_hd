#!/usr/bin/env python3
"""Schematic for the 2026-12-04 weekly: what each history dimension measures at one position t (toy trajectory)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / 'assets/2026-12-04/history_dims_schematic.png'
Y = [0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0]          # Step labels of earlier steps 1..11
C = [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]          # Prefix labels of earlier steps 1..11; t = 12 is the position being scored
T = 12
INK, MUTED, AX = '#191919', '#666666', '#c2c2c2'
ERR, CLEAN = '#ec4647', '#e7e7e7'
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(9.2, 4.6)); ax.set_xlim(-1.6, T + 0.8); ax.set_ylim(-6.2, 3.1); ax.axis('off')
for k in range(1, T + 1):
    x = k - 1
    for row, lab, yv in ((1.2, 'Step', Y), (0.0, 'Prefix', C)):
        if k == T:
            ax.add_patch(Rectangle((x + 0.06, row), 0.88, 0.85, fc='white', ec=INK, lw=1.6, ls='--')); ax.text(x + 0.5, row + 0.42, '?', ha='center', va='center', color=INK, fontsize=11)
        else:
            ax.add_patch(Rectangle((x + 0.06, row), 0.88, 0.85, fc=ERR if yv[k - 1] else CLEAN, ec='white', lw=1))
            ax.text(x + 0.5, row + 0.42, str(yv[k - 1]), ha='center', va='center', color='white' if yv[k - 1] else MUTED, fontsize=9)
    ax.text(x + 0.5, 2.25, str(k), ha='center', va='center', color=MUTED, fontsize=8)
ax.text(-0.2, 1.62, 'Step', ha='right', va='center', color=INK); ax.text(-0.2, 0.42, 'Prefix', ha='right', va='center', color=INK)
ax.text(T - 0.5, 2.85, 't', ha='center', va='center', color=INK, fontsize=10, fontweight='bold')
dims = [('n_err = 4', 'earlier new errors (Step = 1)', [3, 5, 9, 10], 'dots'),
        ('d_err = 2', 'steps since the latest new error', (10, 12), 'span'),
        ('c_P = 6', 'earlier steps with Prefix = 1', [3, 4, 5, 9, 10, 11], 'dots'),
        ('n_res = 1', 'earlier resolutions (Prefix 1 → 0)', [6], 'dots'),
        ('run = 3', 'current error run: consecutive Prefix = 1 up to t − 1', (9, 12), 'span')]
for i, (name, desc, sel, kind) in enumerate(dims):
    y = -0.9 - 1.05 * i; col = PAL[i]
    ax.plot([0, T], [y, y], color=AX, lw=0.6, zorder=0)
    if kind == 'dots':
        for k in sel: ax.plot(k - 0.5, y, 'o', ms=9, color=col, mec='white', mew=1.2, zorder=3)
    else:
        a, b = sel; ax.annotate('', xy=(b - 0.5, y), xytext=(a - 0.5, y), arrowprops=dict(arrowstyle='<->', color=col, lw=2.2))
    ax.text(T + 0.2, y, f'{name}', ha='left', va='center', color=INK, fontweight='bold')
    ax.text(T + 2.9, y, desc, ha='left', va='center', color=MUTED)
ax.set_xlim(-1.6, T + 12.5)
fig.savefig(OUT, dpi=200, bbox_inches='tight'); print('SAVED', OUT)
