#!/usr/bin/env python3
"""Schematic for the 2026-12-04 weekly: which earlier steps each history dimension counts at position t (toy trajectory).
Dimension names match the panel titles of history_dims.png."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / 'assets/2026-12-04/history_dims_schematic.png'
Y = [0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0]          # Step labels of earlier steps 1..11
C = [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]          # Prefix labels of earlier steps 1..11; step 12 = t
T = 12
INK, MUTED, LIGHT, ERR = '#191919', '#666666', '#ececec', '#ec4647'
DIMS = [('Earlier new errors', [3, 5, 9, 10], '4'),
        ('Steps since latest new error', list(range(11, 12)) + [10], '2'),
        ('Earlier steps with Prefix = 1', [3, 4, 5, 9, 10, 11], '6'),
        ('Earlier resolutions', [6], '1'),
        ('Current error run (new)', [9, 10, 11], '3')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(7.2, 3.2)); ax.axis('off')
w, h = 0.8, 0.5
rows = [('Step', Y, 0.0), ('Prefix', C, -0.7)] + [(name, None, -1.6 - 0.55 * i) for i, (name, _, _) in enumerate(DIMS)]
for k in range(1, T + 1):
    ax.text(k, 0.75, 't' if k == T else str(k), ha='center', va='center', color=INK if k == T else MUTED, fontsize=8, fontweight='bold' if k == T else None)
for name, lab, y in rows[:2]:
    ax.text(0.35, y, name, ha='right', va='center', color=INK)
    for k in range(1, T + 1):
        if k == T: ax.add_patch(Rectangle((k - w / 2, y - h / 2), w, h, fc='white', ec=MUTED, lw=1, ls=':')); continue
        ax.add_patch(Rectangle((k - w / 2, y - h / 2), w, h, fc=ERR if lab[k - 1] else LIGHT, ec='none'))
for (name, sel, val), (_, _, y) in zip(DIMS, rows[2:]):
    ax.text(0.35, y, name, ha='right', va='center', color=INK)
    for k in range(1, T):
        ax.add_patch(Rectangle((k - w / 2, y - 0.09), w, 0.18, fc=INK if k in sel else LIGHT, ec='none'))
    ax.text(T, y, val, ha='center', va='center', color=INK, fontweight='bold')
ax.plot([1.4 - 0.9, T + 0.5], [-1.15, -1.15], color=LIGHT, lw=0.8)
ax.set_xlim(-4.6, T + 0.6); ax.set_ylim(-1.6 - 0.55 * 4 - 0.4, 1.0)
fig.savefig(OUT, dpi=200, bbox_inches='tight'); print('SAVED', OUT)
