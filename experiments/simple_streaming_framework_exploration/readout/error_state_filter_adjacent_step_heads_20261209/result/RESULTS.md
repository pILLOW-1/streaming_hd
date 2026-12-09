# Error-state filter with three current-step event heads

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 85.84 | 91.43 |  | 89.93 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 77.90 | 85.78 |  | 90.32 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both arms use Adam weight decay 0.0001. Only the transition heads read the concatenated previous and current retained-step pools. [Control results](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md)

## Change from the current-step control

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current-step heads Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.AdjacentStepConcatFilter.json) | 34 / 3 | -1.46 | +0.86 | 64.55 | 65.33 | +0.78 |
| [Logic](Logic.AdjacentStepConcatFilter.json) | 34 / 11 | +1.11 | -0.17 | 53.94 | 54.74 | +0.79 |
| [Factuality](Factuality.AdjacentStepConcatFilter.json) | 47 / 5 | -0.18 | -0.27 | 72.74 | 70.05 | -2.68 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.AdjacentStepConcatFilter.json) | 2897 | 16151 | 57.88 | 56.51 | -1.38 |
| [Logic](Logic.AdjacentStepConcatFilter.json) | 286 | 865 | 47.36 | 43.29 | -4.07 |
| [Factuality](Factuality.AdjacentStepConcatFilter.json) | 157 | 1515 | 62.56 | 61.39 | -1.17 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
