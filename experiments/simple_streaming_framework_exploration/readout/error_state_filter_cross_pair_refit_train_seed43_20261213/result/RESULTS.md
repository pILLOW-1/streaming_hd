# Qwen TRAIN family holdout

Mean of three partitions. AUROC / pre / post (%). The audit subset is drawn from TRAIN. No official VAL or TEST.

## Step

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 92.73 / 93.63 / 88.84 | 90.03 / 93.26 / 86.38 | 84.82 / 89.13 / 83.66 |
| refit | 92.89 / 93.79 / 88.98 | 90.07 / 93.25 / 86.49 | 84.82 / 89.13 / 83.66 |
| oldpair | 92.89 / 93.79 / 88.98 | 90.07 / 93.25 / 86.49 | 84.82 / 89.13 / 83.66 |
| dualpair | 92.78 / 93.68 / 88.92 | 90.03 / 93.25 / 86.40 | 84.82 / 89.13 / 83.66 |

## Prefix

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 86.72 / 89.27 / 60.58 | 89.78 / 93.25 / 70.61 | 76.17 / 94.77 / 62.26 |
| refit | 86.87 / 89.50 / 59.93 | 89.83 / 93.30 / 70.62 | 76.17 / 94.77 / 62.26 |
| oldpair | 86.88 / 89.50 / 59.97 | 89.82 / 93.29 / 70.62 | 76.17 / 94.77 / 62.26 |
| dualpair | 86.75 / 89.34 / 60.17 | 89.79 / 93.26 / 70.60 | 76.17 / 94.77 / 62.26 |
