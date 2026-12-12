# Prefix positives against recovered negatives

Mean of three TRAIN partitions. Step and Prefix cells give AUROC / pre / post (%). The remaining tables split Prefix post by the current Step label and give all / same trajectory / different trajectory AUROC (%), weighted by pairs within each partition.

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

## New error

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 57.78 / 62.83 / 57.41 | 66.63 / 53.82 / 66.82 | 61.59 / 60.06 / 61.64 |
| balanced | 58.40 / 65.48 / 57.92 | 68.08 / 57.42 / 68.23 | 63.10 / 60.27 / 63.22 |
| recent | 58.49 / 66.85 / 57.95 | 65.88 / 53.39 / 66.06 | 62.74 / 62.40 / 62.75 |
| both | 56.97 / 65.22 / 56.44 | 66.71 / 55.17 / 66.88 | 61.38 / 59.84 / 61.44 |

## Unresolved without new error

| Configuration | Logic | Factuality | Science |
|---|---|---|---|
| base | 61.33 / 65.97 / 61.18 | 74.61 / 63.92 / 74.74 | 64.36 / 63.20 / 64.40 |
| balanced | 60.24 / 67.87 / 59.95 | 75.76 / 64.71 / 75.88 | 63.11 / 61.86 / 63.19 |
| recent | 61.43 / 69.41 / 61.09 | 76.03 / 66.23 / 76.13 | 64.06 / 61.67 / 64.17 |
| both | 59.65 / 66.40 / 59.39 | 75.22 / 65.15 / 75.34 | 62.01 / 61.48 / 62.06 |

Logic mean share of positives without new errors 93.42%. Mean same-trajectory pair share within this group 5.08%.

Factuality mean share of positives without new errors 80.14%. Mean same-trajectory pair share within this group 1.29%.

Science mean share of positives without new errors 93.31%. Mean same-trajectory pair share within this group 2.63%.
