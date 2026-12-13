# Qwen results

TEST AUROC in percent. Step and Prefix show overall / pre / post. All positives are compared against negatives partitioned by earlier retained Prefix history. E1 and E2 produce diagnostic scores only. WD denotes the frozen current-step filter with weight decay 0.01.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 |  |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 |  |
| E4 | 91.45 / 93.84 / 86.10 | 90.17 / 93.11 / 87.50 |  |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.19 / 95.00 / 53.89 | 90.59 / 95.04 / 72.66 |  |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 86.20 / 94.99 / 53.95 | 90.58 / 95.03 / 72.71 |  |
| E4 | 86.23 / 94.97 / 54.14 | 90.58 / 95.00 / 72.79 |  |

## Cross-trajectory U vs R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 54.31 | 73.96 |  |
| E1 | 52.88 | 58.29 |  |
| E2 | 51.39 | 57.76 |  |
| E3 | 54.36 | 73.99 |  |
| E4 | 54.31 | 73.93 |  |

