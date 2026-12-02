#!/usr/bin/env python3
"""Schematic for the 2026-12-04 weekly: the five history dimensions read off one toy trajectory at position t.
One strip = Prefix state per step (red = erroneous); dots = new errors (Step = 1). Names match history_dims.png."""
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
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(8.2, 3.6)); ax.axis('off')
w, h = 0.86, 0.6


def bracket(x0, x1, y, up, text):
    d = 0.15 if up else -0.15
    ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color=INK, lw=1.1)
    ax.text((x0 + x1) / 2, y + (0.12 if up else -0.12), text, ha='center', va='bottom' if up else 'top', color=INK, fontsize=8.5)


# strip: Prefix state, t dotted
for k in range(1, T + 1):
    if k == T: ax.add_patch(Rectangle((k - w / 2, -h / 2), w, h, fc='white', ec=MUTED, lw=1, ls=':')); ax.text(k, 0, 't', ha='center', va='center', color=INK, fontweight='bold'); continue
    ax.add_patch(Rectangle((k - w / 2, -h / 2), w, h, fc=ERR if C[k - 1] else LIGHT, ec='none'))
    ax.text(k, -h / 2 - 0.12, str(k), ha='center', va='top', color=MUTED, fontsize=7)
# new errors: dots above the cells
for k in range(1, T):
    if Y[k - 1]: ax.plot(k, h / 2 + 0.22, 'o', ms=6, color=INK)
ax.text(T + 0.7, h / 2 + 0.22, 'Earlier new errors = 4', ha='left', va='center', color=INK, fontsize=8.5)
# steps since latest new error (above)
bracket(10, T, 1.15, True, 'Steps since latest new error = 2')
# earlier steps with Prefix = 1 (below each red block)
bracket(2.6, 5.4, -1.05, False, '3'); bracket(8.6, 11.4, -1.05, False, '3')
ax.text(T + 0.7, -1.2, 'Earlier steps with Prefix = 1 = 6', ha='left', va='center', color=INK, fontsize=8.5)
# earlier resolutions: the red -> clean boundary
ax.annotate('', xy=(5.5, -h / 2 - 0.02), xytext=(5.5, -1.95), arrowprops=dict(arrowstyle='->', color=INK, lw=1.1))
ax.text(5.5, -2.05, 'Earlier resolutions = 1', ha='center', va='top', color=INK, fontsize=8.5)
# current error run (below, ending at t)
bracket(8.6, 11.4, -2.15, False, '')
ax.text(T + 0.7, -2.3, 'Current error run = 3', ha='left', va='center', color=INK, fontsize=8.5)
ax.plot([11.4, T + 0.6], [-2.15, -2.3], color=LIGHT, lw=0.8); ax.plot([11.4, T + 0.6], [-1.05, -1.2], color=LIGHT, lw=0.8)
ax.add_patch(Rectangle((0.6, 1.35), 0.35, 0.25, fc=ERR, ec='none')); ax.text(1.05, 1.47, 'Prefix = 1', va='center', color=MUTED, fontsize=8)
ax.plot(3.1, 1.47, 'o', ms=6, color=INK); ax.text(3.35, 1.47, 'new error (Step = 1)', va='center', color=MUTED, fontsize=8)
ax.set_xlim(0.3, T + 6.2); ax.set_ylim(-2.9, 1.7)
fig.savefig(OUT, dpi=200, bbox_inches='tight'); print('SAVED', OUT)
