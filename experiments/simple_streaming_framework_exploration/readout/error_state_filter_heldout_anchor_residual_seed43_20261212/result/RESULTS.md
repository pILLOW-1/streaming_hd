# Cross-fitted score residuals on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Base / second profile layers: Logic 48 / 32, Factuality 47 / 32.

## Step

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 |
| Linear | 94.57 / 95.87 / 90.21 | 90.18 / 93.62 / 87.10 |
| Recurrent | 94.53 / 95.87 / 90.06 | 90.18 / 93.62 / 87.10 |

## Prefix

| Configuration | Logic | Fact |
|---|---|---|
| Reference | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 |
| Linear | 86.81 / 91.19 / 60.15 | 88.64 / 93.38 / 66.72 |
| Recurrent | 86.96 / 91.31 / 60.46 | 88.87 / 93.60 / 67.00 |

Logic within-trajectory AUROC for Linear / Recurrent: 56.07 / 54.00.

Factuality within-trajectory AUROC for Linear / Recurrent: 59.14 / 58.65.

Logic anchor TRAIN AUROC (Step, Prefix), in-sample then out-of-fold: 97.55, 91.55 / 91.48, 87.46.

Factuality anchor TRAIN AUROC (Step, Prefix), in-sample then out-of-fold: 95.69, 97.55 / 89.72, 92.12.
