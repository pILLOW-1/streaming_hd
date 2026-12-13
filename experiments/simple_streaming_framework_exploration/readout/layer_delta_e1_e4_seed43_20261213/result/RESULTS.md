# Layer differences and error tracking

12/12 independently verified.

WD denotes the current-step filter with weight decay 0.01. All values are AUROC (%). Cells show overall / pre / post. Each split uses all positive positions and divides negatives by whether an earlier retained Prefix was positive.

## Step TEST

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 | 87.38 / 91.60 / 86.20 |
| E1 | 90.57 / 93.24 / 84.60 | 89.56 / 92.18 / 87.18 | 87.16 / 91.06 / 86.07 |
| E2 | 91.40 / 93.96 / 85.69 | 90.13 / 93.19 / 87.34 | 85.86 / 89.88 / 84.74 |
| E3 | 91.60 / 94.28 / 85.59 | 89.86 / 92.84 / 87.16 | 85.95 / 91.02 / 84.53 |
| E4 | 91.99 / 94.21 / 87.02 | 89.31 / 91.85 / 87.01 | 86.23 / 91.30 / 84.81 |

## Prefix TEST

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.19 / 95.00 / 53.89 | 90.59 / 95.04 / 72.66 | 77.53 / 94.65 / 64.85 |
| E1 | 85.95 / 94.88 / 53.21 | 90.04 / 94.58 / 71.78 | 77.21 / 94.91 / 64.09 |
| E2 | 86.46 / 95.43 / 53.58 | 90.76 / 95.33 / 72.38 | 78.36 / 95.40 / 65.73 |
| E3 | 85.44 / 94.40 / 52.60 | 90.06 / 95.13 / 69.66 | 78.29 / 95.43 / 65.59 |
| E4 | 85.56 / 94.47 / 52.89 | 89.27 / 94.78 / 67.11 | 78.56 / 96.54 / 65.23 |

## VAL selection (upper layer / gap / epoch)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 48 / - / 13 | 47 / - / 8 | 47 / - / 3 |
| E1 | 48 / 16 / 13 | 47 / 1 / 19 | 50 / 4 / 3 |
| E2 | 48 / 1 / 13 | 47 / 4 / 8 | 34 / 1 / 8 |
| E3 | 48 / 8 / 5 | 47 / 1 / 5 | 34 / 16 / 3 |
| E4 | 36 / 16 / 9 | 50 / 8 / 3 | 49 / 4 / 9 |

## What changes after the first error?

E1 tests whether a layer update alone carries the signal. E2 restores the upper layer for Step. E3 and E4 retain both sources. Their linear heads span the same functions, so differences may reflect optimization and regularization.

VAL diagnostics show cross-trajectory / within-trajectory AUROC. Compare unresolved positions without a new error to recovered negatives after an earlier positive Prefix. Count ties as half. The fixed comparison uses the WD layer and gap 1. The selected comparison uses each arm’s joint selection. Neither diagnostic affects selection.

## Fixed VAL pairs

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 59.36 / 62.79 | 67.31 / 64.47 | 64.86 / 54.57 |
| E1 | 57.14 / 63.29 | 66.42 / 59.45 | 65.97 / 61.75 |
| E2 | 57.93 / 63.59 | 66.62 / 60.77 | 66.17 / 58.49 |
| E3 | 57.49 / 61.39 | 67.59 / 59.95 | 59.73 / 54.25 |
| E4 | 58.18 / 61.87 | 66.02 / 62.01 | 64.74 / 57.17 |

## Selected VAL pairs

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 59.36 / 62.79 | 67.31 / 64.47 | 64.86 / 54.57 |
| E1 | 58.39 / 62.57 | 66.42 / 59.45 | 65.97 / 56.68 |
| E2 | 57.93 / 63.59 | 68.07 / 61.60 | 67.01 / 61.63 |
| E3 | 57.51 / 62.31 | 67.59 / 59.95 | 64.00 / 56.92 |
| E4 | 57.34 / 63.73 | 65.60 / 61.45 | 63.23 / 56.60 |

## Paired VAL comparisons

Each cell gives the median AUROC difference in pp and the number of wins among all 227 matched layer pairs. Pairs share data and layers. Counts are descriptive. Correction uses the subset with a positive Prefix on the immediately preceding original step and no new error now.

| Step | Logic | Fact | Science |
|---|---:|---:|---:|
| E2-E1 | +0.75 (181/227) | +0.54 (177/227) | +0.92 (179/227) |
| E3-E2 | -0.01 (111/227) | -0.09 (84/227) | -0.46 (58/227) |
| E4-E3 | +0.09 (131/227) | +0.03 (124/227) | -0.02 (108/227) |

| Prefix | Logic | Fact | Science |
|---|---:|---:|---:|
| E2-E1 | +0.11 (141/227) | +0.34 (189/227) | +0.15 (153/227) |
| E3-E2 | -0.20 (72/227) | -0.16 (87/227) | -0.95 (56/227) |
| E4-E3 | +0.04 (125/227) | -0.05 (101/227) | +0.05 (122/227) |

| Correction | Logic | Fact | Science |
|---|---:|---:|---:|
| E2-E1 | +0.04 (119/227) | +0.04 (122/227) | +0.19 (153/227) |
| E3-E2 | +2.76 (179/227) | +0.82 (148/227) | -0.45 (97/227) |
| E4-E3 | -0.28 (99/227) | -0.04 (111/227) | +0.20 (125/227) |

## Interpretation

E2 improved overall Prefix in all three domains. Pre-error comparisons account for the Logic and Fact gains, where post-error performance fell. Science gained on both subsets, but the joint VAL choice shifted from layer 47 to 34 and Step fell. With the WD layer held fixed, E2 improved cross-trajectory U/R ranking on Science alone.

The Logic correction gain of E3 over E2 did not translate to better overall Prefix ranking across the matched pairs. A correction score at known error positions and an online state estimate answer different questions. The next controlled comparison should hold Step fixed and test whether event features improve persistence versus recovery on VAL. These single-seed results do not establish generalization to other domains.
