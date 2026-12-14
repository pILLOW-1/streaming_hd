# Qwen event readout on VAL

Fixed WD layers. Separate domain fits. The WD row was verified against saved scores. Only aggregates retained for the new variants. No TEST or replay.

## Step AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 89.628 |
| direct | 94.423 | 90.108 | 84.354 | 89.628 |
| hard | 94.423 | 90.108 | 84.354 | 89.628 |
| pair_direct | 94.423 | 90.108 | 84.354 | 89.628 |
| pair_hard | 94.423 | 90.108 | 84.354 | 89.628 |

## Prefix AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 83.220 |
| direct | 85.970 | 89.351 | 74.617 | 83.313 |
| hard | 86.501 | 89.641 | 75.266 | 83.803 |
| pair_direct | 85.858 | 89.498 | 74.928 | 83.428 |
| pair_hard | 86.349 | 89.367 | 74.191 | 83.302 |

## Prefix pre AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 92.465 |
| direct | 90.687 | 94.273 | 95.965 | 93.641 |
| hard | 91.155 | 94.354 | 96.100 | 93.870 |
| pair_direct | 90.587 | 94.346 | 95.736 | 93.556 |
| pair_hard | 91.058 | 94.175 | 96.150 | 93.795 |

## Prefix post AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 63.528 |
| direct | 57.240 | 66.606 | 63.333 | 62.393 |
| hard | 58.154 | 67.856 | 64.254 | 63.422 |
| pair_direct | 57.057 | 67.094 | 63.929 | 62.693 |
| pair_hard | 57.661 | 67.146 | 62.584 | 62.464 |

## Correction AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 44.161 | 61.605 | 57.853 | 54.540 |
| direct | 53.876 | 59.162 | 57.218 | 56.752 |
| hard | 53.543 | 60.598 | 57.810 | 57.317 |
| pair_direct | 54.821 | 60.650 | 58.463 | 57.978 |
| pair_hard | 53.994 | 61.538 | 54.299 | 56.610 |

## Re-entry AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 59.275 | 49.215 | 57.882 | 55.457 |
| direct | 64.853 | 46.293 | 69.730 | 60.292 |
| hard | 64.314 | 46.859 | 68.820 | 59.998 |
| pair_direct | 64.846 | 47.032 | 70.316 | 60.731 |
| pair_hard | 63.786 | 48.381 | 70.346 | 60.838 |

## Correction recall at 1% FPR (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 0.35 | 3.18 | 1.76 | 1.76 |
| direct | 2.10 | 1.27 | 2.00 | 1.79 |
| hard | 1.75 | 3.18 | 2.49 | 2.47 |
| pair_direct | 1.05 | 1.27 | 2.66 | 1.66 |
| pair_hard | 1.05 | 1.91 | 1.07 | 1.34 |

## Correction recall at 5% FPR (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 4.55 | 8.28 | 7.53 | 6.78 |
| direct | 6.29 | 6.37 | 8.94 | 7.20 |
| hard | 5.59 | 7.01 | 8.77 | 7.12 |
| pair_direct | 5.94 | 4.46 | 10.25 | 6.88 |
| pair_hard | 5.24 | 8.28 | 6.97 | 6.83 |

## Re-entry recall at 1% FPR (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 0.87 | 1.98 | 2.54 | 1.79 |
| direct | 5.19 | 4.95 | 4.42 | 4.86 |
| hard | 3.03 | 1.98 | 4.38 | 3.13 |
| pair_direct | 4.33 | 1.98 | 4.33 | 3.55 |
| pair_hard | 4.76 | 2.97 | 4.46 | 4.07 |

## Re-entry recall at 5% FPR (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 7.36 | 8.91 | 9.98 | 8.75 |
| direct | 18.61 | 10.89 | 16.63 | 15.38 |
| hard | 12.99 | 15.84 | 14.88 | 14.57 |
| pair_direct | 18.61 | 8.91 | 17.37 | 14.97 |
| pair_hard | 15.58 | 10.89 | 16.67 | 14.38 |

Empirical ROC points on VAL at or below the indicated FPR. Thresholds are descriptive, not deployment thresholds. No confidence intervals or TEST claims.