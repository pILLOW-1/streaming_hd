# Factorized persistence | Qwen VAL

AUROC / pre / post (%). E0 is the archived WD 0.01 reference. Step scores are frozen. No TEST.

## Step

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| E0 | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| E1 | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| E2 | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| E3 | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| E0 | 68.59 / 97.85 / 59.95 | 92.52 / 97.81 / 72.69 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| E1 | 69.77 / 95.79 / 62.09 | 92.26 / 97.69 / 71.91 | 86.18 / 90.86 / 57.63 | 89.07 / 94.12 / 65.73 | 75.27 / 95.52 / 64.56 |
| E2 | 69.25 / 95.38 / 61.53 | 90.72 / 96.29 / 69.81 | 84.46 / 89.33 / 54.80 | 87.62 / 92.44 / 65.35 | 74.07 / 91.52 / 64.84 |
| E3 | 68.00 / 96.41 / 59.61 | 90.78 / 96.26 / 70.26 | 84.53 / 89.03 / 57.11 | 87.51 / 92.40 / 64.95 | 74.29 / 91.69 / 65.09 |

## State discrimination

Prefix AUROC on earlier-error positions without a new Step error. The index separately reports the internal persistence and history head AUROCs.

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| E0 | 59.36 | 72.42 | 59.11 | 67.09 | 64.61 |
| E1 | 61.56 | 71.60 | 57.55 | 66.17 | 64.83 |
| E2 | 60.96 | 68.55 | 54.20 | 65.32 | 65.07 |
| E3 | 59.13 | 69.53 | 56.73 | 65.08 | 65.13 |

[Selected epochs and unrounded metrics](index.json).
