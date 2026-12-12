# Within-trajectory ranking on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Upper Step / event layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Light | 84.70 / 91.88 / 83.15 |
| Strong | 84.70 / 91.88 / 83.15 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Light | 74.84 / 92.26 / 65.64 |
| Strong | 74.82 / 92.22 / 65.62 |

All clean-current negatives (including never-wrong), within-trajectory macro AUROC (%), Light and Strong: 72.73, 73.25.
