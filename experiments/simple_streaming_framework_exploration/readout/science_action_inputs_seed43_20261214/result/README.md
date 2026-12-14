# Three-action inputs on Qwen Science VAL

Fixed WD Step and layer 47. No TEST. Event AUROC is conditional on the relevant prior state and a negative Step. All Prefix positives are compared with negatives before or after a prior positive.

## Step AUROC (%)

| Arm | Science |
|---|---:|
| WD | 84.354 |
| slow05 | 84.354 |
| E0 | 84.354 |
| E1 | 84.354 |
| E2 | 84.354 |
| E3 | 84.354 |
| E4 | 84.354 |

## Prefix AUROC (%)

| Arm | Science |
|---|---:|
| WD | 74.049 |
| slow05 | 76.401 |
| E0 | 75.546 |
| E1 | 73.759 |
| E2 | 73.115 |
| E3 | 58.395 |
| E4 | 58.395 |

## Prefix pre AUROC (%)

| Arm | Science |
|---|---:|
| WD | 92.533 |
| slow05 | 95.244 |
| E0 | 93.364 |
| E1 | 89.987 |
| E2 | 89.630 |
| E3 | 65.006 |
| E4 | 65.006 |

## Prefix post AUROC (%)

| Arm | Science |
|---|---:|
| WD | 64.279 |
| slow05 | 66.442 |
| E0 | 66.128 |
| E1 | 65.181 |
| E2 | 64.385 |
| E3 | 54.900 |
| E4 | 54.900 |

## Correction AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.853 |
| slow05 | 57.853 |
| E0 | 54.739 |
| E1 | 55.470 |
| E2 | 56.401 |
| E3 | 49.992 |
| E4 | 49.946 |

## Re-entry AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.882 |
| slow05 | 57.882 |
| E0 | 50.950 |
| E1 | 46.829 |
| E2 | 47.951 |
| E3 | 48.334 |
| E4 | 48.598 |

## Crossings at 0.5

| Arm | Epoch | Flips on 25,921 stable positions | Correct crossings on 5,182 changes |
|---|---:|---:|---:|
| WD |  | 4077 | 391 |
| slow05 |  | 325 | 42 |
| E0 | 14 | 392 | 63 |
| E1 | 21 | 474 | 47 |
| E2 | 8 | 481 | 74 |
| E3 | 11 | 50 | 10 |
| E4 | 1 | 50 | 10 |

## Step-only check

Setting repair to one and re-entry to zero yields Prefix = Step. This control gives 58.39 overall, 65.01 pre and 54.90 post. E3 and E4 match those aggregate scores to two decimals. This does not establish identical predictions or the cause.
