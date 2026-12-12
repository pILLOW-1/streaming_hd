# Associative Delta memory

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.34 | 91.41 |  | 90.14 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 78.29 | 86.21 |  | 90.62 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The new model adds three logit residuals read from a 32 x 32 associative Delta memory and freezes the control heads. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | AssociativeDeltaWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.AssociativeDeltaWD1e2.json) | 47 / 13 | -0.04 | +0.75 | 64.85 | 65.78 | +0.93 |
| [Logic](Logic.AssociativeDeltaWD1e2.json) | 48 / 1 | +0.01 | +0.02 | 53.89 | 53.87 | -0.02 |
| [Factuality](Factuality.AssociativeDeltaWD1e2.json) | 47 / 11 | +0.01 | +0.03 | 72.66 | 72.68 | +0.02 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Associative Delta memory rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.AssociativeDeltaWD1e2.json) | 2897 | 16151 | 57.86 | 58.45 | +0.59 |
| [Logic](Logic.AssociativeDeltaWD1e2.json) | 286 | 865 | 44.16 | 44.01 | -0.15 |
| [Factuality](Factuality.AssociativeDeltaWD1e2.json) | 157 | 1515 | 61.61 | 61.96 | +0.35 |

Each domain selects one checkpoint at the fixed control layer by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
