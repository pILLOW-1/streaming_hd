# Low-rank error-content memory

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.31 | 91.48 |  | 89.52 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 65.72 | 77.86 |  | 81.10 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The experimental event heads also read content propagated by state transitions. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Content memory Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.ContentMemory128WD1e2.json) | 45 / 21 | -1.07 | -11.82 | 64.85 | 54.03 | -10.82 |
| [Logic](Logic.ContentMemory128WD1e2.json) | 36 / 26 | +0.08 | -8.33 | 53.89 | 49.83 | -4.06 |
| [Factuality](Factuality.ContentMemory128WD1e2.json) | 35 / 8 | -0.61 | -9.49 | 72.66 | 60.59 | -12.07 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Content memory rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.ContentMemory128WD1e2.json) | 2897 | 16151 | 57.86 | 49.85 | -8.00 |
| [Logic](Logic.ContentMemory128WD1e2.json) | 286 | 865 | 44.16 | 50.56 | +6.40 |
| [Factuality](Factuality.ContentMemory128WD1e2.json) | 157 | 1515 | 61.61 | 51.74 | -9.87 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
