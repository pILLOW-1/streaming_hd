# Error-state filter with three current-step event heads

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.53 | 86.19 |  | 90.59 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Adam weight decay is 0.01 in this arm and 0.0001 in the control. [Control results](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md)

## Change from Adam weight decay 0.0001

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current-step heads Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepFilterWD1e2.json) | 47 / 3 | +0.09 | +0.49 | 64.55 | 64.85 | +0.30 |
| [Logic](Logic.CurrentStepFilterWD1e2.json) | 48 / 13 | +1.09 | +0.24 | 53.94 | 53.89 | -0.05 |
| [Factuality](Factuality.CurrentStepFilterWD1e2.json) | 47 / 8 | +0.02 | -0.01 | 72.74 | 72.66 | -0.07 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepFilterWD1e2.json) | 2897 | 16151 | 57.88 | 57.86 | -0.03 |
| [Logic](Logic.CurrentStepFilterWD1e2.json) | 286 | 865 | 47.36 | 44.16 | -3.20 |
| [Factuality](Factuality.CurrentStepFilterWD1e2.json) | 157 | 1515 | 62.56 | 61.61 | -0.95 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
