# Qwen results

TEST AUROC in percent. Step and Prefix show overall / pre / post. All positives are compared against negatives partitioned by earlier retained Prefix history. E1 and E2 produce diagnostic scores only. WD denotes the frozen current-step filter with weight decay 0.01.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD |  | 90.13 / 93.19 / 87.34 |  |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 |  | 90.13 / 93.19 / 87.34 |  |
| E4 |  | 90.17 / 93.11 / 87.50 |  |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD |  | 90.59 / 95.04 / 72.66 |  |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 |  | 90.58 / 95.03 / 72.71 |  |
| E4 |  | 90.58 / 95.00 / 72.79 |  |

## Cross-trajectory U vs R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD |  | 73.96 |  |
| E1 |  | 58.29 |  |
| E2 |  | 57.76 |  |
| E3 |  | 73.99 |  |
| E4 |  | 73.93 |  |

