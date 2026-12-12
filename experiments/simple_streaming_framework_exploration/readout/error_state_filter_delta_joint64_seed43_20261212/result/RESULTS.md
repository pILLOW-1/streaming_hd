# Joint associative Delta memory

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.39 | 91.32 |  | 90.10 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.71 | 86.32 |  | 90.55 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. All three heads and the associative Delta memory are trained jointly from scratch. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | JointDeltaWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.JointDeltaWD1e2.json) | 47 / 3 | +0.01 | +0.18 | 64.85 | 64.67 | -0.18 |
| [Logic](Logic.JointDeltaWD1e2.json) | 49 / 13 | -0.09 | +0.13 | 53.89 | 54.41 | +0.52 |
| [Factuality](Factuality.JointDeltaWD1e2.json) | 47 / 8 | -0.03 | -0.03 | 72.66 | 72.39 | -0.27 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Joint associative Delta memory rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.JointDeltaWD1e2.json) | 2897 | 16151 | 57.86 | 58.26 | +0.40 |
| [Logic](Logic.JointDeltaWD1e2.json) | 286 | 865 | 44.16 | 51.18 | +7.02 |
| [Factuality](Factuality.JointDeltaWD1e2.json) | 157 | 1515 | 61.61 | 62.34 | +0.74 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
