# Cross-fitted score residuals on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Base / second profile layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Linear | 84.18 / 89.34 / 83.06 |
| Recurrent | 84.22 / 89.03 / 83.18 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Linear | 75.26 / 92.17 / 66.32 |
| Recurrent | 75.32 / 92.31 / 66.33 |

Clean-current with recovered negatives within-trajectory macro AUROC (%), Linear and Recurrent: 51.65, 53.36.

Science anchor TRAIN AUROC (Step, Prefix), in-sample then out-of-fold: 86.67, 77.82 / 82.22, 72.44.
