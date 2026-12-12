# Adjacent transition supervision on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Upper Step / event layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Alllight | 84.70 / 91.88 / 83.15 |
| Allstrong | 84.70 / 91.88 / 83.15 |
| Light | 84.70 / 91.88 / 83.15 |
| Strong | 84.70 / 91.88 / 83.15 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Alllight | 74.78 / 92.30 / 65.52 |
| Allstrong | 74.59 / 92.37 / 65.19 |
| Light | 74.72 / 92.74 / 65.19 |
| Strong | 73.48 / 93.19 / 63.06 |

Clean-current with recovered negatives, within-trajectory macro AUROC (%) in row order excluding reference: 53.68, 56.11, 54.20, 55.29.
