#!/usr/bin/env python3
"""Figures for the 2026-11-30 weekly report: does the post-error challenge persist on the corrected seed43 labels?

  weekly/assets/2026-11-30/history_split.png   A_pre vs A_post per baseline (mean over available combinations), Step / Prefix
  weekly/assets/2026-11-30/history_dims.png    summary: per baseline, mean over combinations of the binned post-error AUROC
  weekly/assets/2026-11-30/neg_<dim>.png       appendix: the same per model x level x domain
  weekly/assets/2026-11-30/rows.json           every number behind the figures

Definitions (as in the 2026-11-21 report). Post = some strictly earlier Prefix = 1 in the trajectory. For each level,
A_pre ranks ALL positives against the negatives before any error, A_post against the negatives after an error, so
AUROC = (1 - r) A_pre + r A_post. Neg-bin curves rank all positives against the post-error negatives of one bin.
History dimensions use only labels of steps k < t:
  n_err  earlier new errors (Step = 1)            d_err  steps since the latest earlier new error
  c_P    earlier steps with Prefix = 1            n_res  earlier resolutions (Prefix 1 -> 0)
Inputs: accepted baseline TEST predictions (A2 and Answer excluded) and assets/labels_seed43 TEST labels, on Cetus:
  python weekly/scripts/2026-11-30_history_challenge.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path("/shared/homes/u26487468/agent_uncertainty_quantification")
RUNS = P / "experiments/streaming_hd/runs"
QW, DG = RUNS / "qwen_baselines_labels_seed43_20261128", RUNS / "ds_gemma_baselines_labels_seed43_20261130"
LAB = P / "assets/labels_seed43"
OUT = Path(__file__).resolve().parents[1] / "assets/2026-11-30"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {"qwen3_8_27b": "Qwen3.8-27B", "deepseek_r1_distill_llama_8b": "DS-L8", "gemma_4_31b_it": "Gemma-4-31B"}
DOMS = ["Math", "Science", "Logic", "Multi-hop", "Factuality"]
CANON = {"streaming": "Streaming", "saplma": "SAPLMA", "global_mean": "Global Mean", "globalmean": "Global Mean", "global mean": "Global Mean",
         "hami": "HaMI", "icr": "ICR", "icr_probe": "ICR", "llmcheck": "LLM-Check", "llm_check": "LLM-Check"}
METHODS = ["SAPLMA", "Streaming", "Global Mean", "HaMI", "ICR", "LLM-Check"]
COL = dict(zip(METHODS, ["#2a9d8f", "#3f74b8", "#b08637", "#8e5ea2", "#c0504d", "#7f7f7f"]))
DIMS = [("n_err", "Earlier new errors", [(1, 1), (2, 2), (3, 4), (5, 10**9)], ["1", "2", "3–4", "≥5"]),
        ("d_err", "Steps since the latest new error", [(1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)], ["1", "2–3", "4–7", "8–15", "≥16"]),
        ("c_P", "Earlier steps with Prefix = 1", [(1, 3), (4, 15), (16, 63), (64, 10**9)], ["1–3", "4–15", "16–63", "≥64"]),
        ("n_res", "Earlier resolutions (Prefix 1→0)", [(0, 0), (1, 1), (2, 10**9)], ["0", "1", "≥2"])]
MIN = 20
INK, MUTED, GRID = "#2b2b2b", "#8a8a85", "#ececea"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c8c8c4",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})


# ------------------------------------------------------------------ inputs
def accepted():
    """(model, domain, method, level) -> TEST prediction file, from the result indices of both experiments."""
    found = {}
    for root in (QW, DG):
        # every accepted result file (the INDEX can lag behind newly accepted results)
        for f in sorted((root / "result").glob("*.json")):
            if f.name.upper().startswith("INDEX"):
                continue
            e = {"file": f.name}
            r = json.loads(f.read_text())
            stem = e["file"][:-5]
            model = r.get("model", "qwen3_8_27b")
            parts = stem.split(".")
            dom, arm = parts[-2], parts[-1]
            level = r.get("level") or arm.rsplit("_", 1)[1]
            if level not in ("step", "prefix"):
                continue
            mkey = (r.get("method") or arm.rsplit("_", 1)[0]).lower()
            if mkey.startswith("a2") or "ACCEPT" not in str(r.get("status", "")).upper() and "PASS" not in str(r.get("status", "")).upper():
                continue
            method = CANON.get(mkey, mkey)
            cand = [root / "checkpoints" / model / dom / arm / "test.npz", root / "checkpoints" / dom / arm / "test.npz",
                    root / dom / arm / "test.npz", root / "fits" / model / dom / mkey / level / "test.npz",
                    root / "fits" / model / dom / mkey / level / "reports/test_predictions.npz"]
            fm = arm.rsplit("_", 1)[0]
            cand += [root / "checkpoints" / dom / (fm[:1].upper() + fm[1:] + "_" + level) / "test.npz",
                     root / "fits" / model / dom / fm / level / "test.npz", root / "fits" / model / dom / fm / level / "reports/test_predictions.npz"]
            hit = next((c for c in cand if c.exists()), None)
            key = (model, dom, method, level)
            if hit is None:
                print("NO PREDICTIONS", root.name, e["file"], flush=True)
            elif key not in found:
                found[key] = hit
    return found


def history(model, dom):
    recs = json.loads((LAB / model / "TEST_LABELS.json").read_text())["cells"][f"{model}.{dom}"]["records"]
    H = {}
    for r in recs:
        ids = r["retained_original_step_ids"]; Y = [int(v) for v in r["step_hallucination"]]; C = [int(v) for v in r["prefix_hallucination"]]
        n_err = c_P = n_res = 0; last_err = first_c = None; prev = 0
        for o, y, c in zip(ids, Y, C):
            onset = last_err if last_err is not None else first_c
            H[f"{r['sample_id']}:{o}"] = dict(y=y, c=c, post=c_P > 0, n_err=n_err, c_P=c_P, n_res=n_res,
                                              d_err=(o - onset) if onset is not None else None)
            if y: n_err += 1; last_err = o
            if c and first_c is None: first_c = o
            if prev == 1 and c == 0: n_res += 1
            c_P += c; prev = c
    return H


def scores(path, level):
    z = np.load(path, allow_pickle=True)
    k = next(k for k in ("scores", "score", level, "prob", "probs", "pred") if k in z.files)
    ids = z["position_id"] if "position_id" in z.files else z["position_ids"]
    return np.array([str(i) for i in ids]), z[k].astype(float).ravel()


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if y.min() == y.max(): return None
    _, inv = np.unique(s, return_inverse=True)
    wn = np.bincount(inv, weights=(y == 0)); wp = np.bincount(inv, weights=(y == 1))
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def vs(pos, neg):
    return auc(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]) if len(pos) >= MIN and len(neg) >= MIN else None


# ------------------------------------------------------------------ numbers
rows, Hc = [], {}
for (model, dom, method, level), path in sorted(accepted().items()):
    H = Hc.setdefault((model, dom), history(model, dom))
    ids, s = scores(path, level)
    m = np.array([i in H for i in ids])
    if m.mean() < 0.99:
        print("ID MISMATCH", model, dom, method, level, f"{m.mean():.3f}", ids[:2], flush=True); continue
    ids, s = ids[m], s[m]; h = [H[i] for i in ids]
    lab = np.array([v["y"] if level == "step" else v["c"] for v in h]); post = np.array([v["post"] for v in h])
    pos, neg_pre, neg_post = s[lab == 1], s[(lab == 0) & ~post], s[(lab == 0) & post]
    row = dict(model=model, domain=dom, method=method, level=level, file=str(path.relative_to(RUNS)), n=len(s),
               AUROC=auc(s, lab), A_pre=vs(pos, neg_pre), A_post=vs(pos, neg_post),
               r=len(neg_post) / max(len(neg_pre) + len(neg_post), 1), n_pos=len(pos), n_neg_pre=len(neg_pre), n_neg_post=len(neg_post), bins={})
    for dim, _, bins, labs in DIMS:
        val = np.array([np.nan if v[dim] is None else v[dim] for v in h], float)
        row["bins"][dim] = [dict(bin=lb, n_neg=int(((lab == 0) & post & (val >= lo) & (val <= hi)).sum()),
                                 auroc=vs(pos, s[(lab == 0) & post & (val >= lo) & (val <= hi)])) for (lo, hi), lb in zip(bins, labs)]
    rows.append(row)
    print("ROW", model, dom, method, level, "AUROC %.3f A_pre %s A_post %s" % (row["AUROC"], row["A_pre"], row["A_post"]), flush=True)
(OUT / "rows.json").write_text(json.dumps(rows, indent=1))


# ------------------------------------------------------------------ Figure 1: A_pre vs A_post per baseline
PRE, POSTC = "#9db9df", "#a8402f"
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
for ax, level in zip(axes, ("step", "prefix")):
    present = [mt for mt in METHODS if any(r["method"] == mt and r["level"] == level and r["A_post"] is not None for r in rows)]
    xs = np.arange(len(present)); w = 0.36
    for x0, mt in zip(xs, present):
        pairs = np.array([(r["A_pre"], r["A_post"]) for r in rows if r["method"] == mt and r["level"] == level
                          and r["A_pre"] is not None and r["A_post"] is not None])
        mean = pairs.mean(0)
        for j, (dx, color) in enumerate(((-w / 2, PRE), (w / 2, POSTC))):
            lo, hi = np.percentile(pairs[:, j], [25, 75]) if len(pairs) > 2 else (pairs[:, j].min(), pairs[:, j].max())
            ax.bar(x0 + dx, mean[j] - 0.5, w * 0.92, bottom=0.5, color=color, zorder=2)
            ax.plot([x0 + dx] * 2, [lo, hi], color=INK, lw=1, alpha=0.55, zorder=3)
            ax.text(x0 + dx, max(mean[j], hi) + 0.012, f"{mean[j]:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.text(x0, 0.505, f"n={len(pairs)}", ha="center", va="bottom", fontsize=8, color="white", zorder=4)
    ax.set_xticks(xs, [mt.replace(" ", "\n") for mt in present]); ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_ylim(0.4, 1.04) if any(r["A_post"] is not None and r["A_post"] < 0.5 for r in rows) else ax.set_ylim(0.5, 1.04)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_title("Step" if level == "step" else "Prefix", color=INK, fontsize=12, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("TEST AUROC")
fig.legend(handles=[Patch(color=PRE, label="Errors vs. correct positions before any error"),
                    Patch(color=POSTC, label="Errors vs. correct positions after an earlier error")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.5)
fig.savefig(OUT / "history_split.png", dpi=180, facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Figures 2-5: negatives after the first error, binned
for dim, dname, bins, labs in DIMS:
    fig, axes = plt.subplots(6, 5, figsize=(15, 15.5), sharey=True)
    for i, (model, level) in enumerate([(m, l) for m in MODELS for l in ("step", "prefix")]):
        for j, dom in enumerate(DOMS):
            ax = axes[i, j]
            got = [r for r in rows if r["model"] == model and r["domain"] == dom and r["level"] == level]
            for r in got:
                y = [r["A_pre"]] + [b["auroc"] for b in r["bins"][dim]]
                ax.plot(range(len(y)), [np.nan if v is None else v for v in y], marker="o", ms=3.5, lw=1.6, color=COL[r["method"]])
            if not got:
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=9)
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=":"); ax.axvline(0.5, color="#dcdcd8", lw=0.7)
            ax.set_xticks(range(len(labs) + 1), ["pre"] + labs, fontsize=8); ax.set_ylim(0.2, 1.02)
            ax.grid(axis="y", color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
            if i == 0: ax.set_title(dom, fontsize=11, color=INK)
            if j == 0: ax.set_ylabel(f"{MODELS[model]}\n{'Step' if level == 'step' else 'Prefix'} AUROC", fontsize=9.5)
    used = [mt for mt in METHODS if any(r["method"] == mt for r in rows)]
    fig.legend(handles=[Line2D([], [], color=COL[mt], marker="o", lw=1.6, ms=4, label=mt) for mt in used],
               loc="upper center", ncol=len(used), frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.supxlabel(f"pre = before any error;  bins = {dname.lower()}", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.01, 1, 0.975))
    fig.savefig(OUT / f"neg_{dim}.png", dpi=130, facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ Summary figure: 4 dimensions, mean over combinations
fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey=True)
short = {"n_err": "Accumulation: earlier new errors", "d_err": "Distance: steps since latest new error",
         "c_P": "Persistence: earlier steps with Prefix = 1", "n_res": "State changes: earlier resolutions"}
for i, level in enumerate(("step", "prefix")):
    for j, (dim, _, bins, labs) in enumerate(DIMS):
        ax = axes[i, j]
        for mt in METHODS:
            got = [r for r in rows if r["method"] == mt and r["level"] == level]
            if not got: continue
            ys, ns = [], []
            for k in range(len(labs) + 1):
                v = [r["A_pre"] if k == 0 else r["bins"][dim][k - 1]["auroc"] for r in got]
                v = [x for x in v if x is not None]
                ys.append(np.mean(v) if v else np.nan); ns.append(len(v))
            ax.plot(range(len(ys)), ys, marker="o", ms=4, lw=1.8, color=COL[mt], label=f"{mt}")
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=":"); ax.axvline(0.5, color="#dcdcd8", lw=0.8)
        ax.set_xticks(range(len(labs) + 1), ["pre"] + labs, fontsize=9); ax.set_ylim(0.1, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.7); ax.spines[["top", "right"]].set_visible(False)
        if i == 0: ax.set_title(short[dim], fontsize=10.5, color=INK)
        if j == 0: ax.set_ylabel(("Step" if level == "step" else "Prefix") + " AUROC", fontsize=11)
used = [mt for mt in METHODS if any(r["method"] == mt for r in rows)]
fig.legend(handles=[Line2D([], [], color=COL[mt], marker="o", lw=1.8, ms=4, label=mt) for mt in used],
           loc="upper center", ncol=len(used), frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.5)
fig.savefig(OUT / "history_dims.png", dpi=170, facecolor="white"); plt.close(fig)
print("done", len(rows), "rows", flush=True)
