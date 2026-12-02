#!/usr/bin/env python3
"""Schematic for the 2026-12-04 weekly: one row per history dimension; each row repeats the same toy trajectory
(cells = Prefix, dots = new errors, last cell = t) and highlights what that dimension counts. Names match history_dims.png."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / 'assets/2026-12-04/history_dims_schematic.png'
Y = [0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0]          # Step labels of earlier steps 1..11
C = [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]          # Prefix labels of earlier steps 1..11; step 12 = t
T = 12
INK, MUTED, LIGHT = '#191919', '#666666', '#ececec'
ERR, ERR_FADE, DOT_FADE = '#ec4647', '#f7c6c6', '#c8c8c8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
ROWS = [('Earlier new errors', '4'), ('Steps since latest new error', '2'), ('Earlier steps with Prefix = 1', '6'),
        ('Earlier resolutions', '1'), ('Current error run (new)', '3')]
fig, ax = plt.subplots(figsize=(7.6, 3.9)); ax.axis('off')
w, h, gap = 0.82, 0.42, 1.05
X0 = 0.0                                     # strip starts at x = 1


def strip(y, cell_hi=(), dot_hi=(), show_dots=True):
    for k in range(1, T + 1):
        if k == T:
            ax.add_patch(Rectangle((k - w / 2, y - h / 2), w, h, fc='white', ec=MUTED, lw=0.8, ls=':')); ax.text(k, y, 't', ha='center', va='center', color=INK, fontsize=8); continue
        fc = (ERR if k in cell_hi else ERR_FADE) if C[k - 1] else LIGHT
        ax.add_patch(Rectangle((k - w / 2, y - h / 2), w, h, fc=fc, ec='none'))
        if show_dots and Y[k - 1]: ax.plot(k, y + h / 2 + 0.13, 'o', ms=3.6, color=INK if k in dot_hi else DOT_FADE)


for i, (name, val) in enumerate(ROWS):
    y = -i * gap
    ax.text(-0.2, y, name, ha='right', va='center', color=INK)
    ax.text(T + 0.9, y, val, ha='center', va='center', color=INK, fontweight='bold')
    if i == 0:                                  # count the dots
        strip(y, dot_hi=(3, 5, 9, 10))
    elif i == 1:                                # distance from the latest dot to t
        strip(y, dot_hi=(10,)); yy = y - h / 2 - 0.12
        ax.plot([10, 10, T, T], [yy + 0.07, yy, yy, yy + 0.07], color=INK, lw=1.1)
    elif i == 2:                                # count the red cells
        strip(y, cell_hi=(3, 4, 5, 9, 10, 11), show_dots=False)
    elif i == 3:                                # count red -> clean changes
        strip(y, show_dots=False); ax.plot([5.5, 5.5], [y - h / 2 - 0.1, y + h / 2 + 0.1], color=INK, lw=1.8)
    else:                                       # the red run that ends right before t
        strip(y, cell_hi=(9, 10, 11), show_dots=False); yy = y - h / 2 - 0.12
        ax.plot([8.6, 8.6, 11.4, 11.4], [yy + 0.07, yy, yy, yy + 0.07], color=INK, lw=1.1)
ax.set_xlim(-6.2, T + 1.4); ax.set_ylim(-4 * gap - 0.6, 0.6)
fig.savefig(OUT, dpi=200, bbox_inches='tight'); print('SAVED', OUT)
