# Qwen TRAIN family holdout

AUROC / pre / post (%). The audit subset is drawn from TRAIN. No official VAL or TEST.

## Step

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 92.45 / 93.21 / 89.86 | 92.19 / 95.45 / 88.52 | 82.30 / 88.59 / 80.92 |
| innovation | 91.97 / 93.00 / 88.48 | 92.14 / 95.11 / 88.80 | 82.33 / 89.34 / 80.80 |
| surprise | 93.41 / 94.29 / 90.44 | 92.39 / 95.53 / 88.85 | 81.58 / 86.09 / 80.59 |

## Prefix

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 85.36 / 89.30 / 58.01 | 93.37 / 96.26 / 72.77 | 69.38 / 95.32 / 55.63 |
| innovation | 86.44 / 90.52 / 58.11 | 93.50 / 96.72 / 70.55 | 70.66 / 95.55 / 57.45 |
| surprise | 85.16 / 89.10 / 57.77 | 93.78 / 96.90 / 71.56 | 73.76 / 97.19 / 61.33 |
