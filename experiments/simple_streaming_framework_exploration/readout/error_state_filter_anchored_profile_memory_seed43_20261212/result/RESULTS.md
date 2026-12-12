# Anchored profile memory on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Base / second profile layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Linear | 84.69 / 90.19 / 83.50 |
| Recurrent | 84.69 / 90.19 / 83.50 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Linear | 75.38 / 93.44 / 65.84 |
| Recurrent | 75.41 / 92.72 / 66.26 |

Clean-current with recovered negatives within-trajectory macro AUROC (%), Linear and Recurrent: 51.91, 50.36.
