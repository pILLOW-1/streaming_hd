#!/usr/bin/env python3
"""L140: Prefix motivation figure in the style of the Step one.

For every accepted Prefix baseline result (TEST), scores are turned into percentiles within that result. Among post-error
steps without a new error, mean percentile of unresolved (Prefix_t = 1) and recovered (Prefix_t = 0) positions is taken
per bin of earlier steps with Prefix = 1; dotted reference = negatives before any error. Averaged over combinations per
baseline, then over baselines.  Usage: l140_prefix_score_lines.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import l136_weekly_figs as F

CB = [(1, 3), (4, 15), (16, 63), (64, 10**9)]; CL = ['1–3', '4–15', '16–63', '≥64']


def main():
    per = {}; cache = {}
    for (model, dom, method, lv), path in sorted(F.accepted().items()):
        if lv != 'prefix': continue
        if (model, dom) not in cache: cache[(model, dom)] = F.history(model, dom)
        H = cache[(model, dom)]; ids, s = F.scores(path, lv); keep = [i for i, k in enumerate(ids) if k in H]
        s = s[keep]; h = [H[ids[i]] for i in keep]; pct = (rankdata(s) - 0.5) / len(s)
        y = np.array([x['y'] for x in h]); c = np.array([x['c'] for x in h]); post = np.array([x['post'] for x in h]); cp = np.array([x['c_P'] for x in h])
        m = post & (y == 0)
        f = lambda sel: float(pct[sel].mean()) if sel.sum() >= 20 else np.nan
        per.setdefault(method, []).append(dict(clean=f(~post & (c == 0)),
                                               U=[f(m & (c == 1) & (cp >= lo) & (cp <= hi)) for lo, hi in CB],
                                               R=[f(m & (c == 0) & (cp >= lo) & (cp <= hi)) for lo, hi in CB]))
    avg = lambda key, j=None: float(np.nanmean([np.nanmean([r[key] if j is None else r[key][j] for r in rr]) for rr in per.values()]))
    clean = avg('clean'); U = [avg('U', j) for j in range(4)]; R = [avg('R', j) for j in range(4)]
    print('clean', round(clean, 3), 'U', [round(v, 3) for v in U], 'R', [round(v, 3) for v in R], 'methods', list(per), flush=True)
    (F.OUT / 'prefix_score_lines.json').write_text(json.dumps(dict(clean=clean, U=U, R=R, per_method={k: v for k, v in per.items()}), indent=1, default=float))
    INK, MUTED, ORANGE, BLUE = '#191919', '#666666', '#f47230', '#257de0'
    plt.rcParams.update({'axes.grid': True, 'axes.grid.axis': 'y'})
    fig, ax = plt.subplots(figsize=(5.0, 3.2)); x = np.arange(4)
    ax.axhline(clean, color=MUTED, lw=1.2, ls=':'); ax.text(3.15, clean, 'before any error', va='center', color=MUTED, fontsize=8)
    ax.plot(x, U, marker='o', ms=5, lw=2.2, color=ORANGE); ax.text(3.15, U[-1] + 0.012, 'error still active', va='center', color=ORANGE, fontsize=8)
    ax.plot(x, R, marker='o', ms=5, lw=2.2, color=BLUE, ls='--', mfc='white'); ax.text(3.15, R[-1] - 0.012, 'already recovered', va='center', color=BLUE, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(CL); ax.set_xlim(-0.3, 4.4); ax.set_ylim(0, 1)
    ax.set_xlabel('Earlier steps with Prefix = 1'); ax.set_ylabel('Prefix score (percentile)')
    F.save(fig, 'M2_prefix_score_lines'); print('DONE', flush=True)


if __name__ == '__main__':
    main()
