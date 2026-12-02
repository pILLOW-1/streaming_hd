#!/usr/bin/env python3
"""L136: four figures for the 2026-12-04 weekly (challenge -> analysis -> motivation -> method status).

F1 challenge   : Prefix A_pre vs A_post of every accepted baseline (3 models x 5 domains, TEST), colour = method.
F2 analysis    : Prefix A_post by history-dimension bin (n_err, d_err, c_P, n_res + NEW run), mean over combinations.
F3 motivation  : correction hazard P(corrected at t | Prefix_{t-1}=1, Step_t=0, run = r) vs r, per model x domain (all splits).
F4 method      : Qwen Multi-hop TEST correction events: AUROC and run-stratified AUROC for Streaming, S, S + own duration,
                 S + true duration (oracle), run alone.
Definitions as in the 2026-11-30 weekly; run_t = consecutive gold Prefix-1 steps ending at t-1.  Usage: l136_weekly_figs.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WK = Path('/shared/homes/u26487468/streaming_hd/weekly/scripts/2026-11-30_history_challenge.py')
G = {'__file__': str(WK), '__name__': 'l136_import'}
exec(compile(''.join(WK.read_text().splitlines(True)[:125]), str(WK), 'exec'), G)
accepted, scores, auc, vs, MODELS, METHODS, LAB = G['accepted'], G['scores'], G['auc'], G['vs'], G['MODELS'], G['METHODS'], G['LAB']
P = Path('/shared/homes/u26487468/agent_uncertainty_quantification'); R = P / 'experiments/streaming_hd/runs/qwen_a2_lens_20261124'
OUT = R / 'l136_weekly_figs'; OUT.mkdir(parents=True, exist_ok=True)
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']      # fixed categorical order
INK, MUTED, GRID, AX = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AX, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'legend.frameon': False})
DOMS = ['Math', 'Science', 'Logic', 'Multi-hop', 'Factuality']
COLM = dict(zip(METHODS, PAL))
DIMS = [('n_err', 'Earlier new errors', [(1, 1), (2, 2), (3, 4), (5, 10**9)], ['1', '2', '3–4', '≥5']),
        ('d_err', 'Steps since latest new error', [(1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)], ['1', '2–3', '4–7', '8–15', '≥16']),
        ('c_P', 'Earlier steps with Prefix = 1', [(1, 3), (4, 15), (16, 63), (64, 10**9)], ['1–3', '4–15', '16–63', '≥64']),
        ('n_res', 'Earlier recoveries', [(0, 0), (1, 1), (2, 10**9)], ['0', '1', '≥2']),
        ('run', 'Current error run', [(0, 0), (1, 1), (2, 3), (4, 15), (16, 10**9)], ['0', '1', '2–3', '4–15', '≥16'])]


def history(model, dom, split='TEST'):
    recs = json.loads((LAB / model / f'{split}_LABELS.json').read_text())['cells'][f'{model}.{dom}']['records']; H = {}
    for r in recs:
        n_err = c_P = n_res = run = 0; last_err = first_c = None; prev = 0
        for o, y, c in zip(r['retained_original_step_ids'], r['step_hallucination'], r['prefix_hallucination']):
            y, c = int(y), int(c); onset = last_err if last_err is not None else first_c
            H[f"{r['sample_id']}:{o}"] = dict(y=y, c=c, prev=prev, post=c_P > 0, n_err=n_err, c_P=c_P, n_res=n_res, run=run,
                                              d_err=(o - onset) if onset is not None else None)
            if y: n_err += 1; last_err = o
            if c and first_c is None: first_c = o
            if prev == 1 and c == 0: n_res += 1
            run = run + 1 if c else 0; c_P += c; prev = c
    return H


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('SAVED', OUT / f'{name}.png', flush=True)


def main():
    LEVELS = ('step', 'prefix'); rows = {lv: [] for lv in LEVELS}; cache = {}
    for (model, dom, method, lv), path in sorted(accepted().items()):
        if lv not in LEVELS: continue
        if (model, dom) not in cache: cache[(model, dom)] = history(model, dom)
        H = cache[(model, dom)]; ids, s = scores(path, lv); keep = [i for i, k in enumerate(ids) if k in H]
        s = s[keep]; h = [H[ids[i]] for i in keep]
        lab = np.array([x['y' if lv == 'step' else 'c'] for x in h]); post = np.array([x['post'] for x in h]); pos = s[lab == 1]
        row = dict(model=model, domain=dom, method=method, A_pre=vs(pos, s[~post & (lab == 0)]), A_post=vs(pos, s[post & (lab == 0)]), bins={})
        for key, _, bins, labs in DIMS:
            v = np.array([(x[key] if x[key] is not None else -1) for x in h])
            row['bins'][key] = [vs(pos, s[post & (lab == 0) & (v >= lo) & (v <= hi)]) for lo, hi in bins]
        rows[lv].append(row)
    (OUT / 'baseline_rows.json').write_text(json.dumps(rows, indent=1, default=float))
    # F1 challenge: Step | Prefix
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7), sharey=True)
    for ax, lv in zip(axes, LEVELS):
        ax.plot([0.3, 1], [0.3, 1], color=AX, lw=1, ls='--', zorder=1)
        for m in METHODS:
            rr = [r for r in rows[lv] if r['method'] == m and r['A_pre'] is not None and r['A_post'] is not None]
            if rr: ax.scatter([r['A_pre'] for r in rr], [r['A_post'] for r in rr], s=22, color=COLM[m], edgecolor='white', linewidth=0.8, label=m, zorder=3)
        ax.set_xlim(0.6, 1.0); ax.set_ylim(0.3, 1.0); ax.set_title(lv.capitalize(), fontsize=10); ax.set_xlabel('A_pre  (vs. negatives before any error)')
    axes[0].set_ylabel('A_post  (vs. negatives after an error)'); axes[1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=COLM[m], label=m) for m in METHODS if any(r['method'] == m for lv in LEVELS for r in rows[lv])], loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    save(fig, 'F1_challenge_Apre_vs_Apost')
    # F2 analysis: rows Step / Prefix x history dimensions
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), sharey='row')
    for i, lv in enumerate(LEVELS):
        for ax, (key, title, bins, labs) in zip(axes[i], DIMS):
            for m in METHODS:
                rr = [r for r in rows[lv] if r['method'] == m]
                if not rr: continue
                y = [np.nanmean([r['bins'][key][j] for r in rr if r['bins'][key][j] is not None]) if any(r['bins'][key][j] is not None for r in rr) else np.nan for j in range(len(bins))]
                ax.plot(range(len(bins)), y, marker='o', ms=4, lw=2, color=COLM[m], label=m)
                pre = np.nanmean([r['A_pre'] for r in rr if r['A_pre'] is not None])
                ax.plot([-1.2, 0], [pre, y[0]], ls=':', lw=1.2, color=COLM[m]); ax.plot(-1.2, pre, marker='o', ms=4, mfc='white', mec=COLM[m], mew=1.5, ls='')
            ax.axvline(-0.6, color=GRID, lw=1)
            ax.set_xticks([-1.2] + list(range(len(bins)))); ax.set_xticklabels(['pre'] + list(labs)); ax.axhline(0.5, color=AX, lw=1)
            if i == 0: ax.set_title(title, fontsize=9, color=INK if key != 'run' else PAL[7])
        axes[i][0].set_ylabel(f'{lv.capitalize()} A_post')
    axes[0][-1].legend(handles=[plt.Line2D([], [], marker='o', lw=2, color=COLM[m], label=m) for m in METHODS if any(r['method'] == m for lv in LEVELS for r in rows[lv])], loc='center left', bbox_to_anchor=(1.02, 0.0), fontsize=7.5); fig.tight_layout(); save(fig, 'F2_analysis_history_dims')
    if __import__('os').environ.get('ONLY_F12'): return
    # F3 motivation: correction hazard vs run
    RB = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 64), (65, 10**9)]; RL = ['1', '2', '3–4', '5–8', '9–16', '17–64', '≥65']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True); haz = {}
    for ax, model in zip(axes, MODELS):
        for j, dom in enumerate(DOMS):
            runs, corr = [], []
            for sp in ('TRAIN', 'VAL', 'TEST'):
                try: H = history(model, dom, sp)
                except Exception: continue
                for x in H.values():
                    if x['prev'] == 1 and x['y'] == 0: runs.append(x['run']); corr.append(1 - x['c'])
            if not runs: continue
            runs, corr = np.array(runs), np.array(corr)
            hz = [float(corr[(runs >= lo) & (runs <= hi)].mean()) if ((runs >= lo) & (runs <= hi)).sum() >= 30 and corr[(runs >= lo) & (runs <= hi)].sum() > 0 else np.nan for lo, hi in RB]
            haz[f'{model}.{dom}'] = hz
            ax.plot(range(len(RB)), hz, marker='o', ms=4, lw=2, color=PAL[j], label=dom)
        ax.set_yscale('log'); ax.set_ylim(2e-4, 1); ax.set_xticks(range(len(RB))); ax.set_xticklabels(RL); ax.set_xlabel('Current error run r'); ax.set_title(MODELS[model], fontsize=9)
    axes[0].set_ylabel('P(corrected at t | run = r)'); axes[-1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    (OUT / 'hazard.json').write_text(json.dumps(haz, indent=1)); save(fig, 'F3_motivation_correction_hazard')
    # F4 method status (Qwen Multi-hop TEST correction events)
    r121 = json.loads((R / 'l121_baseline_events/rows.json').read_text())
    st = next(r for r in r121 if r['model'] == 'qwen3_8_27b' and r['domain'] == 'Multi-hop' and r['method'] == 'Streaming')
    l132 = json.loads((R / 'l132_empirical_hazard/Multi-hop.json').read_text())
    pick = lambda name: l132['layers'][str(l132['selected'][name])][name]['TEST']['ev_g1']
    bars = [('Streaming', st['UvR'], st['strat_run_UvR']), ('S', pick('S (no duration)')['ev_UvR'], pick('S (no duration)')['ev_strat_run']),
            ('S + own duration', pick('belief empirical prior+content')['ev_UvR'], pick('belief empirical prior+content')['ev_strat_run']),
            ('S + true duration (oracle)', pick('oracle gold length empirical prior+content')['ev_UvR'], pick('oracle gold length empirical prior+content')['ev_strat_run']),
            ('run alone', st['run_UvR'], None)]
    fig, ax = plt.subplots(figsize=(6.2, 3.0)); w = 0.16
    for k, (name, a, b) in enumerate(bars):
        for g, v in enumerate((a, b)):
            if v is None: continue
            x = g + (k - 2) * w; ax.bar(x, v - 0.4, w * 0.92, bottom=0.4, color=PAL[k], label=name if g == 0 else None)
            ax.text(x, v + 0.008, f'{v:.2f}', ha='center', va='bottom', fontsize=7, color=INK)
    ax.axhline(0.5, color=AX, lw=1); ax.set_ylim(0.4, 1.0); ax.set_xticks([0, 1]); ax.set_xticklabels(['U vs R AUROC', 'U vs R AUROC within equal run'])
    ax.set_ylabel('Correction events (TEST)'); ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7.5); save(fig, 'F4_method_status')
    (OUT / 'F4_values.json').write_text(json.dumps(bars, indent=1, default=float)); print('DONE', flush=True)


if __name__ == '__main__':
    main()
