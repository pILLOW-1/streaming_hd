# Error-state filter with stopped gradients

4 of 5 domains independently verified (three original domains plus the two-domain Cetus extension).

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | **80.57** | 85.84 | **91.18** | 93.77 | **90.11** |
| Error-state filter (full BPTT; trajectory batch) |  | 83.04 | 86.94 |  | 88.67 |
| Error-state filter (stop-gradient; trajectory batch) | 80.51 | **87.16** | 90.81 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Error-state filter (full BPTT; trajectory batch) |  | **78.36** | 83.87 |  | 90.13 |
| Error-state filter (stop-gradient; trajectory batch) | **67.05** | 77.61 | **86.08** | **91.88** | **90.61** |

The comparison uses the published [fixed exponential](../../fixed_exponential_trajectory_batch_seed43_20261206/result/RESULTS.md) and [full-BPTT error-state filter](../../error_state_filter_trajectory_seed43_20261208/result/RESULTS.md) controls.

## Frozen models and error-history decomposition

| Domain | Layer | Epoch | Step A_pre | Step A_post | Step r | Prefix A_pre | Prefix A_post | Prefix r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.ErrorStateFilterStopGradTrajectory.json) | 48 | 11 | 92.95 | 86.02 | 0.3091 | 94.57 | 54.93 | 0.2142 |
| [Factuality](Factuality.ErrorStateFilterStopGradTrajectory.json) | 47 | 8 | 93.14 | 87.35 | 0.5242 | 95.05 | 72.75 | 0.1991 |
| [Science](Science.ErrorStateFilterStopGradTrajectory.json) | 46 | 3 | 91.68 | 85.89 | 0.7817 | 95.09 | 64.66 | 0.5744 |

| [Multi-hop](Multi-hop.ErrorStateFilterStopGradTrajectory.json) | 48 | 7 | 96.02 | 92.60 | 0.6481 | 96.77 | 72.34 | 0.2002 |

| [Math](Math.ErrorStateFilterStopGradTrajectory.json) | 35 | 5 | 91.31 | 79.56 | 0.9192 | 96.09 | 59.51 | 0.7939 |

AUROCs are percentages. Each decomposition keeps the same positive pool. A_pre and A_post use negatives before and after an earlier positive Prefix, respectively. The weight r is the fraction of negatives in the latter group.

Each domain uses 64 independent candidate layers. Joint VAL mean AUROC, mean AP and lower marginal BCE determine the checkpoint. The selected checkpoint runs on TEST once. Aggregate acceptance records also report AP, accuracy, BCE, counts and prediction checks.
