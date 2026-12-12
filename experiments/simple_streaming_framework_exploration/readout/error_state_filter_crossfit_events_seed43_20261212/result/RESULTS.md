# Cross-fitted event inputs on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Step / event layers: Logic 48 / 48, Factuality 47 / 47, Science 47 / 32.

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Insample | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Crossfit | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Insample | 86.34 / 90.91 / 58.47 | 88.92 / 93.68 / 66.95 | 75.27 / 94.44 / 65.14 |
| Crossfit | 86.23 / 90.93 / 57.57 | 89.09 / 93.92 / 66.77 | 74.78 / 93.37 / 64.95 |

## Step generalization diagnostic on TRAIN

AUROC differences measure in-sample optimism. They do not establish probability calibration. The same archived Step predictions are used for VAL in both fits.

| Domain | Full fit | Out of fold | Epochs per Step fold |
|---|---|---|---|
| Logic | 97.55 | 91.48 | 13 |
| Factuality | 95.69 | 89.72 | 8 |
| Science | 86.67 | 82.22 | 3 |
