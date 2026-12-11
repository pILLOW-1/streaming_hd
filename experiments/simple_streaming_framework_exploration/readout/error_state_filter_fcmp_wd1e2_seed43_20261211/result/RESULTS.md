# Trajectory-mean memory

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.63 | 91.74 |  | 89.42 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 80.15 | 85.94 |  | 89.62 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The experimental event heads also read the mean of earlier retained steps. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | FCMP Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.FCMPWD1e2.json) | 34 / 14 | -1.75 | +2.62 | 64.85 | 68.04 | +3.19 |
| [Logic](Logic.FCMPWD1e2.json) | 48 / 9 | +0.33 | -0.25 | 53.89 | 53.60 | -0.29 |
| [Factuality](Factuality.FCMPWD1e2.json) | 47 / 7 | -0.71 | -0.97 | 72.66 | 68.67 | -3.99 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Content memory rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.FCMPWD1e2.json) | 2897 | 16151 | 57.86 | 51.88 | -5.97 |
| [Logic](Logic.FCMPWD1e2.json) | 286 | 865 | 44.16 | 51.36 | +7.20 |
| [Factuality](Factuality.FCMPWD1e2.json) | 157 | 1515 | 61.61 | 65.12 | +3.51 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
