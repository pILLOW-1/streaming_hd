# Qwen TRAIN family holdout

Mean of three partitions. AUROC / pre / post (%). The audit subset is drawn from TRAIN. No official VAL or TEST.

## Step

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 90.03 / 91.19 / 84.48 | 88.91 / 92.54 / 85.88 | 82.02 / 89.09 / 80.94 |
| split | 90.82 / 92.04 / 84.98 | 88.47 / 92.04 / 85.44 | 82.24 / 87.74 / 81.42 |
| event | 90.05 / 91.40 / 83.43 | 88.77 / 92.48 / 85.68 | 81.87 / 89.44 / 80.73 |
| surprise | 91.15 / 92.42 / 85.13 | 88.47 / 92.04 / 85.44 | 81.42 / 88.11 / 80.41 |

## Prefix

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 83.24 / 86.66 / 55.38 | 92.89 / 95.94 / 72.39 | 70.37 / 95.12 / 58.59 |
| split | 83.63 / 87.08 / 55.67 | 92.91 / 95.87 / 72.99 | 70.21 / 96.76 / 57.87 |
| event | 83.09 / 86.52 / 54.43 | 92.87 / 95.88 / 72.67 | 70.21 / 94.76 / 58.51 |
| surprise | 83.22 / 86.54 / 55.92 | 93.05 / 96.00 / 73.10 | 70.85 / 95.99 / 59.35 |
