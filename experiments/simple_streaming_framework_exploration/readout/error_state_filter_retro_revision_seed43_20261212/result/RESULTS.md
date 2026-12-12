# Retrospective revision on Qwen VAL

Each cell in the first two tables gives overall / pre / post AUROC (%). Empty cells indicate unavailable outputs or pending domains. The current step and prefix scores share one checkpoint per domain and arm.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 93.95 / 96.01 / 87.07 | 89.19 / 93.00 / 85.77 | 83.62 / 92.42 / 81.72 |
| E4 | 94.02 / 96.14 / 86.94 | 89.35 / 93.07 / 86.02 | 82.58 / 89.92 / 80.99 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| E1 |  |  |  |
| E2 | 84.19 / 88.53 / 57.77 | 86.82 / 91.90 / 63.35 | 73.66 / 89.77 / 65.15 |
| E3 | 84.15 / 88.50 / 57.69 | 86.87 / 91.98 / 63.22 | 72.85 / 90.78 / 63.37 |
| E4 | 87.07 / 91.82 / 58.14 | 89.12 / 93.80 / 67.45 | 75.04 / 95.42 / 64.27 |

## Previous Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 86.75 | 89.00 | 74.02 |
| E1 | 84.73 | 86.33 | 73.86 |
| E2 | 83.66 | 85.99 | 73.79 |
| E3 | 83.55 | 85.86 | 72.89 |
| E4 | 83.66 | 85.92 | 70.46 |

## Previous Prefix when currently clean

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 88.60 | 83.23 | 72.56 |
| E1 | 87.33 | 81.62 | 74.95 |
| E2 | 86.31 | 81.52 | 73.07 |
| E3 | 86.32 | 81.63 | 74.88 |
| E4 | 86.28 | 82.08 | 73.51 |

## Step against negatives immediately after a Step error

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 84.36 | 80.71 | 77.01 |
| E1 |  |  |  |
| E2 |  |  |  |
| E3 | 81.17 | 79.24 | 75.33 |
| E4 | 80.80 | 79.44 | 75.08 |

## Active versus recovered

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 59.46 | 67.29 | 64.67 |
| E1 |  |  |  |
| E2 | 57.15 | 63.21 | 65.29 |
| E3 | 57.04 | 62.88 | 63.30 |
| E4 | 58.30 | 67.85 | 64.53 |

## Active versus recovered with equal historical error counts

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 39.21 | 52.47 | 50.84 |
| E1 |  |  |  |
| E2 | 44.09 | 45.58 | 56.34 |
| E3 | 44.31 | 44.71 | 52.30 |
| E4 | 39.71 | 52.04 | 50.21 |

## Correction in the unresolved risk set

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 44.16 | 61.61 | 57.85 |
| E1 |  |  |  |
| E2 | 54.68 | 60.58 | 52.91 |
| E3 | 54.36 | 61.46 | 54.87 |
| E4 | 57.50 | 61.27 | 54.01 |

## Previous Prefix NLL

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 0.2573 | 0.4128 | 0.6013 |
| E1 | 0.3413 | 0.4674 | 0.6569 |
| E2 | 0.2911 | 0.4701 | 0.6885 |
| E3 | 0.2911 | 0.4710 | 0.6399 |
| E4 | 0.2837 | 0.4761 | 0.7333 |

## Previous Prefix NLL on corrections

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 1.5576 | 0.7866 | 0.6976 |
| E1 | 0.7320 | 0.7882 | 0.3880 |
| E2 | 1.5854 | 0.7256 | 0.6047 |
| E3 | 1.5987 | 0.7618 | 0.7298 |
| E4 | 1.5336 | 0.7376 | 0.5135 |

## Previous Prefix NLL on continuations

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 1.6524 | 0.4204 | 0.5972 |
| E1 | 0.8088 | 0.4766 | 0.3519 |
| E2 | 1.7660 | 0.4665 | 0.4782 |
| E3 | 1.7930 | 0.4998 | 0.6924 |
| E4 | 1.6906 | 0.4614 | 0.5040 |

## Previous Prefix NLL when previously clean

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 0.0831 | 0.3861 | 0.5935 |
| E1 | 0.2854 | 0.4378 | 0.9717 |
| E2 | 0.1107 | 0.4649 | 0.8947 |
| E3 | 0.1076 | 0.4396 | 0.5890 |
| E4 | 0.1113 | 0.4771 | 0.9787 |

## Selected epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 13 | 8 | 3 |
| E1 | 3 | 7 | 1 |
| E2 | 6 | 3 | 14 |
| E3 | 6 | 3 | 3 |
| E4 | 6 | 6 | 11 |

## Interpretation

E0 uses the previous retained Prefix prediction. E1 to E4 use the current observation to predict the preceding label. First positions are excluded from these retrospective comparisons. NLL uses natural logs and lower is better. Corrections and continuations share a positive preceding label, so their subgroup NLL must be read alongside the clean subgroup.

Step proximity retains every positive and restricts negatives to positions immediately after a retained Step error. State discrimination uses positions with an earlier Prefix error and no new error. Matching restricts positive-negative pairs to the same number of earlier Prefix-positive steps, weighting by pair count. Correction uses positions with previous Prefix one and current Step zero. All results are exploratory VAL estimates. No TEST inference.
