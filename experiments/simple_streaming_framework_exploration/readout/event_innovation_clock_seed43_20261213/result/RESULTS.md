# Event innovation clock on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Half | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Rise | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Fall | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repair | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Return | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Edge | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Conflict | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Half | 86.901 | 89.114 | 74.903 | 69.128 | 92.736 |
| Rise | 86.353 | 88.919 | 73.594 | 68.048 | 92.591 |
| Fall | 86.813 | 89.257 | 74.291 | 68.103 | 92.645 |
| Repair | 86.658 | 88.861 | 74.327 | 68.351 | 92.684 |
| Return | 86.648 | 89.151 | 74.203 | 68.594 | 92.662 |
| Edge | 86.136 | 88.849 | 73.360 | 67.764 | 92.538 |
| Conflict | 84.897 | 88.792 | 71.982 | 66.554 | 92.313 |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Half | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Rise | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Fall | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Repair | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Return | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Edge | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Conflict | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 97.852 | 97.810 |
| Half | 91.405 | 93.988 | 93.331 | 98.293 | 97.859 |
| Rise | 90.791 | 93.783 | 92.346 | 96.917 | 97.808 |
| Fall | 91.293 | 94.148 | 92.688 | 97.369 | 97.869 |
| Repair | 91.069 | 93.683 | 92.720 | 97.431 | 97.812 |
| Return | 91.148 | 94.059 | 92.966 | 97.622 | 97.856 |
| Edge | 90.563 | 93.777 | 91.869 | 96.588 | 97.773 |
| Conflict | 89.202 | 93.712 | 90.458 | 94.793 | 97.801 |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Half | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Rise | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Fall | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Repair | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Return | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Edge | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Conflict | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 59.946 | 72.693 |
| Half | 59.463 | 66.587 | 65.163 | 60.512 | 73.540 |
| Rise | 59.322 | 66.437 | 63.682 | 59.520 | 73.042 |
| Fall | 59.522 | 66.648 | 64.567 | 59.457 | 73.071 |
| Repair | 59.789 | 66.574 | 64.605 | 59.760 | 73.469 |
| Return | 59.240 | 66.465 | 64.285 | 60.019 | 73.198 |
| Edge | 59.175 | 66.073 | 63.576 | 59.248 | 72.919 |
| Conflict | 58.678 | 66.051 | 62.215 | 58.211 | 71.751 |

## Which transitions benefit from damping?

All pairs compare unresolved positives with recovered negatives, both with earlier positive history and no current Step error. Stable pairs compare persistence with continued recovery. Flip pairs compare re-entry with immediate correction. Entries are changes from WD within each subset, in percentage points. Small flip subsets can be noisy.

| Domain | Stable pairs | Flip pairs | Half stable | Half flip | Rise stable | Rise flip | Fall stable | Fall flip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | 903060 | 66066 | +0.28 | -1.80 | -0.35 | -0.47 | +0.81 | -3.33 |
| Factuality | 346935 | 15857 | -0.48 | +0.28 | -0.51 | -0.16 | -0.40 | +0.47 |
| Science | 157788888 | 6619645 | +1.10 | -0.24 | -0.70 | -0.19 | +0.32 | -0.61 |
| Math | 809953299 | 42350097 | +1.00 | -0.58 | -0.50 | -0.08 | -0.42 | -1.47 |
| Multi-hop | 2907264 | 180304 | +1.31 | -0.98 | +0.79 | -0.70 | +0.91 | -1.42 |

## Interpretation

Half improves stable pairs and worsens flip pairs in four domains. Factuality reverses both signs. Rise trails Half on overall Prefix in every domain. A change in transition logit alone does not tell us when to retain or replace state. These are descriptive comparisons on reused VAL data. Pair counts are dependent and do not represent independent observations.

The conditional difference between two prior states is explicit. Hold the current heads fixed, set the prior to unresolved or recovered, and subtract the two predicted unresolved probabilities. The result is (1 - q)(1 - rho - eta). With both rates halved, this contrast increases by (1 - q)(rho + eta)/2. This algebra predicts increased dependence on prior state, but does not guarantee any ranking improvement.

Related [Step pair accounting](../../history_pair_crossover_seed43_20261213/result/RESULTS.md) distinguishes changes in history-group ordering from changes within groups.
