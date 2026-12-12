# Qwen multi-onset episode filter on VAL

Overall / pre / post AUROC (%) for a single selected checkpoint per domain. Differences in pp use unrounded scores. Each task holds all positives fixed and splits negatives by earlier retained Prefix errors.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current-step WD 0.01 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Episode filter | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Difference (pp) | +0.00 / +0.00 / +0.00 | +0.00 / +0.00 / +0.00 | +0.00 / +0.00 / +0.00 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current-step WD 0.01 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Episode filter | 86.64 / 91.00 / 60.11 | 88.85 / 93.54 / 67.19 | 73.86 / 90.98 / 64.81 |
| Difference (pp) | -0.06 / -0.17 / +0.59 | -0.06 / -0.15 / +0.40 | -0.19 / -1.56 / +0.53 |

## Step recent

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current-step WD 0.01 | 84.36 | 80.71 | 77.01 |
| Episode filter | 84.36 | 80.71 | 77.01 |
| Difference (pp) | +0.00 | +0.00 | +0.00 |

## Active recovered

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current-step WD 0.01 | 59.46 | 67.29 | 64.67 |
| Episode filter | 60.03 | 67.53 | 65.20 |
| Difference (pp) | +0.57 | +0.24 | +0.53 |

## Matched state

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current-step WD 0.01 | 39.21 | 52.47 | 50.84 |
| Episode filter | 42.53 | 53.29 | 51.73 |
| Difference (pp) | +3.32 | +0.82 | +0.89 |

## Selection

| Domain | Layer | Epoch | Trained | Alpha | Gamma | Matched pairs |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 48 | 13 | 23 | 0.042094 | -0.000241 | 34569 |
| Factuality | 47 | 8 | 18 | 0.154623 | 0.002680 | 24656 |
| Science | 47 | 3 | 13 | 0.006345 | -0.002091 | 689446 |

Step recent retains all Step positives and restricts negatives to the position immediately after a new error. Active versus recovered compares Prefix labels after prior error with no current Step error. Matched state further restricts pairs to equal counts of earlier Prefix-positive positions, weighted by pair count.

Exploratory VAL only. Earlier pilots used this VAL set. This experiment evaluates the full recurrence and does not isolate the effect of individual components.
