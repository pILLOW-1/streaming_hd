# Anchored profile memory on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Base / second profile layers: Logic 48 / 32, Factuality 47 / 32.

## Step

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 |
| Linear | 94.47 / 95.69 / 90.38 | 90.19 / 93.36 / 87.36 |
| Recurrent | 94.47 / 95.69 / 90.38 | 90.19 / 93.36 / 87.36 |

## Prefix

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 |
| Linear | 86.85 / 91.23 / 60.13 | 88.69 / 93.43 / 66.78 |
| Recurrent | 86.88 / 91.25 / 60.25 | 88.87 / 93.59 / 67.04 |

Logic within-trajectory AUROC for Linear / Recurrent: 55.03 / 52.52.

Factuality within-trajectory AUROC for Linear / Recurrent: 59.92 / 58.87.
