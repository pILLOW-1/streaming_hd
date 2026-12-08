# Error-state filter results

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 80.57 | 85.84 | 91.18 | 93.77 | 90.11 |
| Error-state filter (trajectory batch) |  | 83.04 | 86.94 |  | 88.67 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Error-state filter (trajectory batch) |  | 78.36 | 83.87 |  | 90.13 |

## Frozen models and error-history decomposition

| Domain | Layer | Epoch | Step A_pre | Step A_post | Step r | Prefix A_pre | Prefix A_post | Prefix r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.ErrorStateFilterTrajectory.json) | 48 | 30 | 89.16 | 81.96 | 0.3091 | 92.60 | 51.84 | 0.2142 |
| [Factuality](Factuality.ErrorStateFilterTrajectory.json) | 47 | 4 | 92.53 | 85.17 | 0.5242 | 95.17 | 69.83 | 0.1991 |
| [Science](Science.ErrorStateFilterTrajectory.json) | 34 | 3 | 88.26 | 81.58 | 0.7817 | 95.19 | 65.88 | 0.5744 |

AUROCs are percentages. Each decomposition keeps the same positive pool. A_pre and A_post use negatives before and after an earlier positive Prefix, respectively. The weight r is the fraction of negatives in the latter group.

Each domain uses 64 independent candidate layers. Joint VAL mean AUROC, mean AP and lower marginal BCE determine the checkpoint. The selected checkpoint runs on TEST once. Aggregate acceptance records also report AP, accuracy, BCE, counts and prediction checks.
