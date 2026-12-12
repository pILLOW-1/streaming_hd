# Qwen TRAIN family holdout

Mean of three partitions. AUROC / pre / post (%). The audit subset is drawn from TRAIN. No official VAL or TEST.

## Step

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 92.54 / 94.69 / 85.47 | 89.72 / 92.28 / 87.11 | 82.96 / 88.14 / 81.69 |
| balanced | 92.96 / 95.12 / 86.14 | 89.66 / 92.15 / 87.11 | 83.01 / 88.97 / 81.54 |
| recent | 93.00 / 95.01 / 86.57 | 89.75 / 92.25 / 87.21 | 82.74 / 88.87 / 81.27 |
| both | 93.09 / 95.08 / 86.71 | 89.78 / 92.37 / 87.12 | 83.54 / 89.72 / 82.00 |

## Prefix

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 87.79 / 91.48 / 61.23 | 92.16 / 95.78 / 73.12 | 77.25 / 96.61 / 64.19 |
| balanced | 88.15 / 91.99 / 60.35 | 92.13 / 95.54 / 74.20 | 75.74 / 94.29 / 63.10 |
| recent | 88.11 / 91.81 / 61.48 | 92.40 / 95.89 / 74.06 | 76.88 / 95.90 / 63.98 |
| both | 87.70 / 91.55 / 59.73 | 92.12 / 95.66 / 73.50 | 74.92 / 93.89 / 61.95 |
