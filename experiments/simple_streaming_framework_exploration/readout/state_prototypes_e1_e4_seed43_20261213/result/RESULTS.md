# Qwen results

TEST AUROC in percent. Step and Prefix show overall / pre / post. All positives are compared against negatives partitioned by earlier retained Prefix history. E1 and E2 produce diagnostic scores only. WD denotes the frozen current-step filter with weight decay 0.01.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 | 87.38 / 91.60 / 86.20 |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 | 87.38 / 91.60 / 86.20 |
| E4 | 91.45 / 93.84 / 86.10 | 90.17 / 93.11 / 87.50 | 87.75 / 92.14 / 86.52 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.19 / 95.00 / 53.89 | 90.59 / 95.04 / 72.66 | 77.53 / 94.65 / 64.85 |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 86.20 / 94.99 / 53.95 | 90.58 / 95.03 / 72.71 | 77.50 / 94.61 / 64.83 |
| E4 | 86.23 / 94.97 / 54.14 | 90.58 / 95.00 / 72.79 | 77.81 / 95.06 / 65.02 |

## Cross-trajectory U vs R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 54.31 | 73.96 | 65.19 |
| E1 | 52.88 | 58.29 | 54.27 |
| E2 | 51.39 | 57.76 | 55.21 |
| E3 | 54.36 | 73.99 | 65.12 |
| E4 | 54.31 | 73.93 | 65.07 |

## Where the Prefix post-error gain comes from

All positives split into N (new error) and U (positive Prefix without a new error). Both are ranked against R (recovered). This decomposition includes positives without a prior retained error. The stricter cross-trajectory diagnostic above excludes them.

| Domain | U share | E4 change N vs R (pp) | E4 change U vs R (pp) | E4 change overall post (pp) |
|---|---:|---:|---:|---:|
| Logic | 90.92% | +2.764 | +0.003 | +0.254 |
| Factuality | 77.96% | +0.678 | -0.027 | +0.129 |
| Science | 93.22% | +3.995 | -0.109 | +0.169 |

## TRAIN cross-validation

Mean over three held-out folds at the original feature layer. Each TRAIN question family contains one trajectory. No VAL or TEST tuning of the fold length.

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 52.22 | 54.63 | 56.52 |
| E2 | 51.43 | 53.70 | 55.22 |

