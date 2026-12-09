# Error-state filter with learnable step aggregation

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 87.14 | 92.12 |  | 87.76 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 77.64 | 86.67 |  | 88.71 |

The [current-step control](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md) uses a fixed exponential step pool. Both detectors follow retained original steps.

| Domain | Layer / epoch | Δ Step | Δ Prefix | Fixed Prefix A_post | Learned Prefix A_post | Δ A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.LearnableAggrCurrentStepFilter.json) | 47 / 3 | -0.15 | +0.60 | 64.55 | 64.72 | +0.17 |
| [Logic](Logic.LearnableAggrCurrentStepFilter.json) | 48 / 5 | +1.80 | +0.72 | 53.94 | 54.57 | +0.63 |
| [Factuality](Factuality.LearnableAggrCurrentStepFilter.json) | 47 / 5 | -2.34 | -1.89 | 72.74 | 71.04 | -1.70 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.LearnableAggrCurrentStepFilter.json) | 2897 | 16151 | 57.88 | 56.93 | -0.96 |
| [Logic](Logic.LearnableAggrCurrentStepFilter.json) | 286 | 865 | 47.36 | 44.56 | -2.80 |
| [Factuality](Factuality.LearnableAggrCurrentStepFilter.json) | 157 | 1515 | 62.56 | 61.00 | -1.56 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
