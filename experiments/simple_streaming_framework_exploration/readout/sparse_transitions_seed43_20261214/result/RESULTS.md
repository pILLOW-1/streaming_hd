# Sparse transition diagnostics

AUROC (%) on saved VAL predictions. The original layer was previously selected on VAL. Thresholds alone are cross-fitted. The JSON threshold rows correspond to held-out folds 0, 1, 2 and the full VAL fit, with columns in correction, re-entry, new-error order.

## Step

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 94.42 | 90.11 | 84.35 |
| E1 | 94.42 | 90.11 | 84.35 |
| E2 | 94.42 | 90.11 | 84.35 |
| E3 | 94.42 | 90.11 | 84.35 |

## Prefix

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.70 | 88.91 | 74.05 |
| E1 | 86.27 | 89.30 | 73.12 |
| E2 | 84.00 | 89.32 | 67.17 |
| E3 | 78.40 | 76.37 | 67.37 |

## Prefix A_pre

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.17 | 93.69 | 92.53 |
| E1 | 90.72 | 94.39 | 90.32 |
| E2 | 88.38 | 94.40 | 85.68 |
| E3 | 82.89 | 79.89 | 84.96 |

## Prefix A_post

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 59.51 | 66.79 | 64.28 |
| E1 | 59.22 | 65.77 | 64.03 |
| E2 | 57.38 | 65.80 | 57.39 |
| E3 | 51.05 | 60.09 | 58.07 |

## Prefix sensitivity with fallback one

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.70 | 88.91 | 74.05 |
| E1 | 86.27 | 89.30 | 73.12 |
| E2 | 84.00 | 89.32 | 67.17 |
| E3 | 78.40 | 76.37 | 67.37 |

## Same-sample VAL fit for comparison only

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.70 | 88.91 | 74.05 |
| E1 | 86.27 | 89.33 | 73.09 |
| E2 | 85.04 | 89.36 | 72.05 |
| E3 | 78.64 | 78.89 | 69.13 |
