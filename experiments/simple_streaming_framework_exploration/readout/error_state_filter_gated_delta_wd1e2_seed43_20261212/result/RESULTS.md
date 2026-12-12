# Gated delta

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (gated delta; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.19 | 91.61 |  | 90.23 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (gated delta; stop-gradient; trajectory batch; weight decay 1e-2) |  | 75.77 | 83.70 |  | 90.28 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Three current-step heads q,g,v. rho=g*(1-v), eta=g*v. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | GatedDeltaWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.GatedDeltaWD1e2.json) | 46 / 3 | -0.19 | -1.76 | 64.85 | 63.15 | -1.70 |
| [Logic](Logic.GatedDeltaWD1e2.json) | 48 / 28 | +0.21 | -2.49 | 53.89 | 52.97 | -0.93 |
| [Factuality](Factuality.GatedDeltaWD1e2.json) | 47 / 6 | +0.11 | -0.31 | 72.66 | 72.36 | -0.31 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Gated delta rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.GatedDeltaWD1e2.json) | 2897 | 16151 | 57.86 | 56.75 | -1.11 |
| [Logic](Logic.GatedDeltaWD1e2.json) | 286 | 865 | 44.16 | 49.57 | +5.41 |
| [Factuality](Factuality.GatedDeltaWD1e2.json) | 157 | 1515 | 61.61 | 60.32 | -1.29 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
