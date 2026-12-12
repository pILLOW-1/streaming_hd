# State observation update on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Step / event layers: Logic 48 / 48, Factuality 47 / 47, Science 47 / 32.

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Active | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Dual | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Active | 84.67 / 89.06 / 57.94 | 87.42 / 92.56 / 63.68 | 72.88 / 92.05 / 62.75 |
| Dual | 77.22 / 80.35 / 58.14 | 87.65 / 92.80 / 63.82 | 74.12 / 90.64 / 65.38 |
