# Fixed-layer validation | Qwen3.8-27B

Validation only. Every readout uses the same retained positions and selects its own joint validation epoch. Changes in Step scores can reflect the selected epoch. The event heads do not backpropagate through the Step probability.

## Step AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 94.31 | 89.93 | 84.41 |
| E1 | 94.42 | 90.06 | 84.06 |
| E2 | 94.39 | 90.19 | 84.45 |
| E3 | 94.31 | 90.19 | 84.63 |
| E4 | 94.70 | 89.93 | 84.41 |

## Prefix AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 85.98 | 89.02 | 74.79 |
| E1 | 86.10 | 89.13 | 68.18 |
| E2 | 85.38 | 86.49 | 68.94 |
| E3 | 85.55 | 88.64 | 66.79 |
| E4 | 85.57 | 89.16 | 74.19 |

## Prefix A_pre (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 90.64 | 94.07 | 95.21 |
| E1 | 90.71 | 94.26 | 93.87 |
| E2 | 90.12 | 91.85 | 93.33 |
| E3 | 90.08 | 93.97 | 93.07 |
| E4 | 90.07 | 93.99 | 94.55 |

## Prefix A_post (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 57.62 | 65.66 | 63.99 |
| E1 | 58.05 | 65.39 | 54.61 |
| E2 | 56.49 | 61.71 | 56.04 |
| E3 | 57.98 | 64.02 | 52.90 |
| E4 | 58.14 | 66.83 | 63.43 |

## Correction AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 43.26 | 59.94 | 55.39 |
| E1 | 44.43 | 64.70 | 43.60 |
| E2 | 49.01 | 48.49 | 50.79 |
| E3 | 48.68 | 61.66 | 57.17 |
| E4 | 50.21 | 57.86 | 55.68 |

## Re-entry AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 61.74 | 52.37 | 52.32 |
| E1 | 47.51 | 53.00 | 58.32 |
| E2 | 45.58 | 53.70 | 49.71 |
| E3 | 50.00 | 49.91 | 58.01 |
| E4 | 50.78 | 54.19 | 51.59 |

## Selected epoch

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 4 | 9 | 6 |
| E1 | 9 | 7 | 3 |
| E2 | 7 | 6 | 15 |
| E3 | 4 | 6 | 17 |
| E4 | 25 | 9 | 6 |

## Coverage

| Domain | Retained TRAIN + VAL | VAL | Corrections / eligible | Re-entries / eligible |
|---|---:|---:|---:|---:|
| Logic | 39603 | 10647 | 286 / 1151 | 231 / 1275 |
| Factuality | 16299 | 4167 | 157 / 1672 | 101 / 330 |
| Science | 157302 | 39445 | 2897 / 19048 | 2285 / 12054 |

Prefix A_pre and A_post compare all positives with negatives before and after any earlier positive Prefix, respectively. Correction and re-entry require a current negative Step and an adjacent retained original predecessor. For correction the preceding Prefix is positive. For re-entry it is negative with at least one earlier positive Prefix. The respective targets are a negative and a positive current Prefix. Metrics were recomputed from saved validation scores via average ranks.

One seed. No TEST inference. Scores compare readouts at fixed layers and cannot establish a causal interpretation of the delimiter.
