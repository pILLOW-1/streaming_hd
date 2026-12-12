# Nonlinear token residuals on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Base / second profile layers: Logic 48 / 32, Factuality 47 / 32.

## Step

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 |
| Shallow | 94.38 / 95.70 / 89.99 | 90.38 / 93.50 / 87.58 |
| Deep | 94.21 / 95.52 / 89.84 | 90.28 / 93.44 / 87.45 |

## Prefix

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 |
| Shallow | 86.74 / 91.17 / 59.71 | 88.60 / 93.35 / 66.63 |
| Deep | 86.47 / 90.91 / 59.39 | 88.50 / 93.23 / 66.62 |

Logic within-trajectory AUROC for Shallow / Deep: 53.41 / 54.91.

Factuality within-trajectory AUROC for Shallow / Deep: 58.81 / 56.88.
