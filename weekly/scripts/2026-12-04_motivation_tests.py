#!/usr/bin/env python3
"""L138: two diagnostics that turn the history observations into causes (accepted baselines, TEST, all 15 combinations).

M1 Step  : Step AUROC (all Step positives vs. one group of Step negatives) by distance to the latest new error, with the
           post-error negatives split by the CURRENT Prefix label: still erroneous (Prefix_t = 1, the error carries on)
           vs. recovered (Prefix_t = 0).  'pre' = negatives before any error.
M2 Prefix: unresolved (U: Prefix_t = 1) vs. recovered (R: Prefix_t = 0) among post-error steps without a new error,
           AUROC computed WITHIN strata of earlier erroneous steps (c_P), i.e. at equal accumulated error.
Curves: mean over each baseline's combinations; a cell enters only with >= 20 items in each class.  Usage: l138_motivation_tests.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import l136_weekly_figs as F

OUT = F.OUT
DB = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)]; DL = ['1', '2–3', '4–7', '8–15', '≥16']
CB = [(1, 3), (4, 15), (16, 63), (64, 10**9)]; CL = ['1–3', '4–15', '16–63', '≥64']


def two(pos, neg):
    return F.auc(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]) if len(pos) >= 20 and len(neg) >= 20 else None


def main():
    acc = F.accepted(); rows = {'step': [], 'prefix': []}; cache = {}
    for (model, dom, method, lv), path in sorted(acc.items()):
        if lv not in rows: continue
        if (model, dom) not in cache: cache[(model, dom)] = F.history(model, dom)
        H = cache[(model, dom)]; ids, s = F.scores(path, lv); keep = [i for i, k in enumerate(ids) if k in H]
        s = s[keep]; h = [H[ids[i]] for i in keep]
        y = np.array([x['y'] for x in h]); c = np.array([x['c'] for x in h]); post = np.array([x['post'] for x in h])
        d = np.array([x['d_err'] if x['d_err'] is not None else -1 for x in h]); cp = np.array([x['c_P'] for x in h])
        if lv == 'step':
            pos = s[y == 1]; neg = (y == 0)
            r = dict(method=method, pre=two(pos, s[neg & ~post]),
                     carry=[two(pos, s[neg & post & (c == 1) & (d >= lo) & (d <= hi)]) for lo, hi in DB],
                     recov=[two(pos, s[neg & post & (c == 0) & (d >= lo) & (d <= hi)]) for lo, hi in DB])
        else:
            m = post & (y == 0)
            r = dict(method=method, overall=two(s[m & (c == 1)], s[m & (c == 0)]),
                     strat=[two(s[m & (c == 1) & (cp >= lo) & (cp <= hi)], s[m & (c == 0) & (cp >= lo) & (cp <= hi)]) for lo, hi in CB])
        rows[lv].append(dict(model=model, domain=dom, **r))
    (OUT / 'motivation_rows.json').write_text(json.dumps(rows, indent=1, default=float))
    mean = lambda vals: float(np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else np.nan
    # M1 Step
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for m in F.METHODS:
        rr = [r for r in rows['step'] if r['method'] == m]
        if not rr: continue
        pre = mean([r['pre'] for r in rr]); col = F.COLM[m]
        car = [mean([r['carry'][j] for r in rr]) for j in range(len(DB))]; rec = [mean([r['recov'][j] for r in rr]) for j in range(len(DB))]
        ax.plot(range(len(DB)), car, marker='o', ms=4, lw=2, color=col, label=m)
        ax.plot(range(len(DB)), rec, marker='o', ms=4, lw=1.4, ls='--', color=col, mfc='white')
        ax.plot(-1.2, pre, marker='o', ms=4, mfc='white', mec=col, mew=1.5, ls='')
    ax.axvline(-0.6, color=F.GRID, lw=1); ax.axhline(0.5, color=F.AX, lw=1)
    ax.set_xticks([-1.2] + list(range(len(DB)))); ax.set_xticklabels(['pre'] + DL); ax.set_xlabel('Steps since latest new error'); ax.set_ylabel('Step AUROC')
    h1 = [plt.Line2D([], [], color=F.COLM[m], lw=2, label=m) for m in F.METHODS if any(r['method'] == m for r in rows['step'])]
    h2 = [plt.Line2D([], [], color=F.INK, lw=2, label='negatives still in error'), plt.Line2D([], [], color=F.INK, lw=1.4, ls='--', label='negatives recovered')]
    ax.legend(handles=h1 + h2, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7.5); F.save(fig, 'M1_step_carry_vs_recovered')
    # M2 Prefix
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for m in F.METHODS:
        rr = [r for r in rows['prefix'] if r['method'] == m]
        if not rr: continue
        col = F.COLM[m]; st = [mean([r['strat'][j] for r in rr]) for j in range(len(CB))]
        ax.plot(range(len(CB)), st, marker='o', ms=4, lw=2, color=col, label=m)
        ax.plot(-1.2, mean([r['overall'] for r in rr]), marker='o', ms=4, mfc='white', mec=col, mew=1.5, ls='')
    ax.axvline(-0.6, color=F.GRID, lw=1); ax.axhline(0.5, color=F.AX, lw=1)
    ax.set_xticks([-1.2] + list(range(len(CB)))); ax.set_xticklabels(['all'] + CL); ax.set_xlabel('Earlier steps with Prefix = 1 (stratum)')
    ax.set_ylabel('Prefix AUROC, unresolved vs. recovered'); ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    F.save(fig, 'M2_prefix_state_at_equal_accumulation')
    for lv in rows:
        for m in F.METHODS:
            rr = [r for r in rows[lv] if r['method'] == m]
            if not rr: continue
            if lv == 'step': print('STEP', m, 'pre %.3f' % mean([r['pre'] for r in rr]), 'carry', [round(mean([r['carry'][j] for r in rr]), 3) for j in range(len(DB))], 'recov', [round(mean([r['recov'][j] for r in rr]), 3) for j in range(len(DB))], flush=True)
            else: print('PREFIX', m, 'overall %.3f' % mean([r['overall'] for r in rr]), 'strat', [round(mean([r['strat'][j] for r in rr]), 3) for j in range(len(CB))], flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
