# Separate event depths on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Step / event layers: Logic 48 / 46, Factuality 47 / 46, Science 47 / 32.

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Alternate | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Paired | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Alternate | 86.16 / 90.83 / 57.73 | 88.80 / 93.95 / 65.00 | 75.27 / 94.44 / 65.14 |
| Paired | 85.98 / 90.63 / 57.65 | 88.76 / 94.15 / 63.81 | 74.65 / 94.12 / 64.37 |
