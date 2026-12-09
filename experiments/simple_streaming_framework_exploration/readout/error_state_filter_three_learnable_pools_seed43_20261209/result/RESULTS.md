# Error-state filter with three event-specific token pools

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 87.14 | 92.12 |  | 87.76 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 86.53 | 90.45 |  | 87.65 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 77.64 | 86.67 |  | 88.71 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 78.15 | 87.10 |  | 89.91 |

The [current-step control](../../error_state_filter_learnable_aggr_seed43_20261209/result/RESULTS.md) uses one shared learned step pool. Both detectors follow retained original steps.

| Domain | Layer / epoch | Δ Step | Δ Prefix | Shared pool Prefix A_post | Three pools Prefix A_post | Δ A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.ThreeLearnablePoolsCurrentStepFilter.json) | 34 / 3 | -0.61 | +0.51 | 64.72 | 66.12 | +1.40 |
| [Logic](Logic.ThreeLearnablePoolsCurrentStepFilter.json) | 48 / 4 | -1.67 | +0.43 | 54.57 | 57.05 | +2.48 |
| [Factuality](Factuality.ThreeLearnablePoolsCurrentStepFilter.json) | 50 / 5 | -0.12 | +1.20 | 71.04 | 71.72 | +0.68 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.ThreeLearnablePoolsCurrentStepFilter.json) | 2897 | 16151 | 56.93 | 55.71 | -1.22 |
| [Logic](Logic.ThreeLearnablePoolsCurrentStepFilter.json) | 286 | 865 | 44.56 | 45.27 | +0.71 |
| [Factuality](Factuality.ThreeLearnablePoolsCurrentStepFilter.json) | 157 | 1515 | 61.00 | 58.66 | -2.34 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
