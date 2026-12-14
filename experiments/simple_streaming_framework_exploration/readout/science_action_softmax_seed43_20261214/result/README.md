# Action competition on Qwen Science VAL

Fixed WD Step and layer 47. No TEST. Event AUROC is conditional on the relevant prior state and a negative Step. All Prefix positives are compared with negatives before or after a prior positive.

## Step AUROC (%)

| Arm | Science |
|---|---:|
| WD | 84.354 |
| slow05 | 84.354 |
| softmax | 84.354 |
| softmax_ce | 84.354 |

## Prefix AUROC (%)

| Arm | Science |
|---|---:|
| WD | 74.049 |
| slow05 | 76.401 |
| softmax | 75.546 |
| softmax_ce | 74.752 |

## Prefix pre AUROC (%)

| Arm | Science |
|---|---:|
| WD | 92.533 |
| slow05 | 95.244 |
| softmax | 93.364 |
| softmax_ce | 94.334 |

## Prefix post AUROC (%)

| Arm | Science |
|---|---:|
| WD | 64.279 |
| slow05 | 66.442 |
| softmax | 66.128 |
| softmax_ce | 64.402 |

## Correction AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.853 |
| slow05 | 57.853 |
| softmax | 54.739 |
| softmax_ce | 53.081 |

## Re-entry AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.882 |
| slow05 | 57.882 |
| softmax | 50.950 |
| softmax_ce | 61.050 |

## Crossings at 0.5

| Arm | Epoch | Flips on 25,921 stable positions | Correct crossings on 5,182 changes |
|---|---:|---:|---:|
| WD |  | 4077 | 391 |
| slow05 |  | 325 | 42 |
| softmax | 14 | 392 | 63 |
| softmax_ce | 14 | 728 | 95 |
