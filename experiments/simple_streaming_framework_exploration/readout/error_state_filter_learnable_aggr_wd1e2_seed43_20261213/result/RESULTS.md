# Error-state filter with learnable step aggregation

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.04 | 91.98 |  | 88.69 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.34 | 86.05 |  | 89.23 |

The [current-step control](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md) uses a fixed exponential step pool. Both detectors follow retained original steps.

| Domain | Layer / epoch | Δ Step | Δ Prefix | Fixed Prefix A_post | Learned Prefix A_post | Δ A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.LearnableAggrCurrentStepFilter.json) | 34 / 3 | -1.34 | -0.19 | 64.85 | 65.18 | +0.33 |
| [Logic](Logic.LearnableAggrCurrentStepFilter.json) | 48 / 5 | +0.58 | -0.14 | 53.89 | 53.01 | -0.88 |
| [Factuality](Factuality.LearnableAggrCurrentStepFilter.json) | 47 / 5 | -1.44 | -1.36 | 72.66 | 69.66 | -3.00 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.LearnableAggrCurrentStepFilter.json) | 2897 | 16151 | 57.86 | 57.48 | -0.37 |
| [Logic](Logic.LearnableAggrCurrentStepFilter.json) | 286 | 865 | 44.16 | 46.85 | +2.69 |
| [Factuality](Factuality.LearnableAggrCurrentStepFilter.json) | 157 | 1515 | 61.61 | 60.80 | -0.80 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
