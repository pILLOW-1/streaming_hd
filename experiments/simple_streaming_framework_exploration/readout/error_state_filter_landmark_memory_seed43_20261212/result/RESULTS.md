# Landmark memory on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Landmark | 94.29 / 95.81 / 89.21 | 89.96 / 93.74 / 86.57 | 80.63 / 84.22 / 79.85 |
| Memory | 94.06 / 95.63 / 88.79 | 89.62 / 93.03 / 86.56 | 81.11 / 86.33 / 79.98 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Landmark | 86.13 / 90.80 / 57.67 | 89.04 / 94.37 / 64.41 | 72.06 / 92.84 / 61.08 |
| Memory | 85.89 / 90.71 / 56.56 | 88.91 / 94.39 / 63.55 | 71.98 / 93.13 / 60.81 |
