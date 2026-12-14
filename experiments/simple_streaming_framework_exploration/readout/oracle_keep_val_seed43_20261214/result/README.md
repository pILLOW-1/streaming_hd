# Qwen Prefix retention on VAL

All eight input archives match the frozen VAL hashes and AUROCs. Matching domain pairs have identical ordered IDs and labels. The WD counts and post scores for Raw, Keep and Repair also pass a separate sequential implementation with tie-averaged ranks. No detector replay or TEST access.

## Overall (%)

| Configuration | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| wd / raw | 86.70 | 88.91 | 74.05 | 68.59 | 92.52 |
| wd / keep | 90.26 | 91.10 | 88.84 | 89.57 | 94.36 |
| wd / repair | 87.33 | 89.27 | 81.62 | 76.38 | 92.62 |
| wd / boundary | 82.91 | 80.13 | 62.29 | 57.94 | 83.11 |
| wd / mean | 85.57 | 87.01 | 71.62 | 67.12 | 90.01 |
| wd / strongest | 80.56 | 85.89 | 67.94 | 79.24 | 91.37 |
| wd / noise | 49.33 | 50.47 | 50.03 | 50.14 | 50.11 |
| wd / noise_keep | 79.03 | 86.16 | 91.37 | 92.74 | 88.98 |
| gate / raw | 86.90 | 89.28 | 75.65 |  |  |
| gate / keep | 88.71 | 90.76 | 84.04 |  |  |
| gate / repair | 87.29 | 89.37 | 79.51 |  |  |
| gate / boundary | 82.67 | 79.84 | 61.66 |  |  |
| gate / mean | 85.50 | 87.34 | 72.49 |  |  |
| gate / strongest | 84.20 | 86.75 | 65.85 |  |  |
| gate / noise | 49.33 | 50.47 | 50.03 |  |  |
| gate / noise_keep | 79.03 | 86.16 | 91.37 |  |  |

## A_pre (%)

| Configuration | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| wd / raw | 91.17 | 93.69 | 92.53 | 97.85 | 97.81 |
| wd / keep | 92.88 | 94.91 | 96.06 | 98.93 | 97.96 |
| wd / repair | 91.32 | 93.98 | 94.55 | 98.34 | 97.82 |
| wd / boundary | 87.32 | 87.81 | 79.89 | 91.44 | 92.09 |
| wd / mean | 90.21 | 92.67 | 90.97 | 97.60 | 96.98 |
| wd / strongest | 84.51 | 90.83 | 79.90 | 95.51 | 95.59 |
| wd / noise | 49.42 | 50.51 | 49.98 | 50.05 | 50.06 |
| wd / noise_keep | 77.08 | 85.28 | 85.74 | 87.46 | 88.13 |
| gate / raw | 91.45 | 94.10 | 93.39 |  |  |
| gate / keep | 92.21 | 94.78 | 95.55 |  |  |
| gate / repair | 91.60 | 94.17 | 94.78 |  |  |
| gate / boundary | 87.50 | 87.71 | 80.48 |  |  |
| gate / mean | 90.18 | 93.00 | 92.07 |  |  |
| gate / strongest | 88.36 | 91.87 | 80.37 |  |  |
| gate / noise | 49.42 | 50.51 | 49.98 |  |  |
| gate / noise_keep | 77.08 | 85.28 | 85.74 |  |  |

## A_post (%)

| Configuration | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| wd / raw | 59.51 | 66.79 | 64.28 | 59.95 | 72.69 |
| wd / keep | 74.31 | 73.47 | 85.03 | 86.80 | 80.84 |
| wd / repair | 63.03 | 67.48 | 74.78 | 69.89 | 73.12 |
| wd / boundary | 56.00 | 44.63 | 52.99 | 48.05 | 49.47 |
| wd / mean | 57.33 | 60.89 | 61.40 | 58.11 | 63.87 |
| wd / strongest | 56.52 | 63.10 | 61.62 | 74.43 | 75.55 |
| wd / noise | 48.82 | 50.27 | 50.06 | 50.17 | 50.30 |
| wd / noise_keep | 90.94 | 90.24 | 94.35 | 94.30 | 92.16 |
| gate / raw | 59.13 | 67.04 | 66.27 |  |  |
| gate / keep | 67.40 | 72.15 | 77.95 |  |  |
| gate / repair | 61.05 | 67.21 | 71.45 |  |  |
| gate / boundary | 53.26 | 43.45 | 51.71 |  |  |
| gate / mean | 56.99 | 61.18 | 62.15 |  |  |
| gate / strongest | 58.84 | 63.07 | 58.17 |  |  |
| gate / noise | 48.82 | 50.27 | 50.06 |  |  |
| gate / noise_keep | 90.94 | 90.24 | 94.35 |  |  |

## Errors at a fixed threshold of 0.5

Each position at or after the first positive counts once. Lost means a wrong prediction after at least one correct call in the same contiguous gold state. No hit yet includes wrong calls at run onset. These are position counts, not events.

| Model | Domain | Positions | Wrong | Lost | No hit yet | Lost / wrong |
|---|---|---:|---:|---:|---:|---:|
| wd | Science | 32750 | 12575 | 5702 | 6873 | 45.34% |
| wd | Logic | 2546 | 1140 | 238 | 902 | 20.88% |
| wd | Factuality | 2383 | 681 | 80 | 601 | 11.75% |
| wd | Math | 79545 | 28514 | 12279 | 16235 | 43.06% |
| wd | Multi-hop | 7539 | 1345 | 57 | 1288 | 4.24% |
| gate | Logic | 2546 | 1001 | 105 | 896 | 10.49% |
| gate | Factuality | 2383 | 579 | 33 | 546 | 5.70% |
| gate | Science | 32750 | 11940 | 2741 | 9199 | 22.96% |

Keep and Repair both use true labels. Even random scores improve under Keep. Boundary, mean and strongest use true run boundaries but select scores without checking the state direction. Strongest retains the score farthest from 0.5 so far, breaking ties by recency. Changes also reflect different selected layers and epochs. No oracle score is an attainable gain estimate.
