# Profile Step and L32 events on Qwen VAL

Each cell gives AUROC / A_pre / A_post in percent. Each configuration uses one independently trained detector per domain. [Full precision](index.json). No TEST scores were used.

Upper Step / event layers: Science 47 / 32.

## Step

| Configuration | Science |
|---|---|
| Reference | 84.35 / 89.89 / 83.16 |
| Event | 84.70 / 91.88 / 83.15 |
| Residual | 84.70 / 91.88 / 83.15 |

## Prefix

| Configuration | Science |
|---|---|
| Reference | 74.05 / 92.53 / 64.28 |
| Event | 74.78 / 92.22 / 65.56 |
| Residual | 74.54 / 91.45 / 65.60 |
