# Temporal profile residuals on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Upper Step / event layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Offset | 84.30 / 91.05 / 82.84 |
| Temporal | 84.25 / 91.13 / 82.77 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Offset | 74.87 / 93.27 / 65.14 |
| Temporal | 74.59 / 95.23 / 63.67 |
