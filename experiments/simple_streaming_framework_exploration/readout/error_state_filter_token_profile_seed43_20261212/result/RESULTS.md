# Mismatched projection diagnostic on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). Both projections used the first hidden layer. Exclude these results from aligned comparisons. No TEST scores were used.

Single hidden layer / additional weight origin: Logic 48 / 32, Factuality 47 / 32, Science 47 / 32.

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Profile | 93.52 / 95.56 / 86.70 | 89.89 / 93.06 / 87.05 | 84.84 / 91.47 / 83.41 |
| Innovation | 93.19 / 94.53 / 88.68 | 89.61 / 92.78 / 86.77 | 84.82 / 92.02 / 83.26 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Profile | 77.09 / 80.00 / 59.33 | 86.82 / 91.80 / 63.76 | 74.80 / 90.55 / 66.48 |
| Innovation | 83.19 / 87.06 / 59.63 | 87.04 / 91.93 / 64.45 | 75.15 / 91.28 / 66.63 |
