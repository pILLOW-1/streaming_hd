# Qwen transition confirmation

Can a filter distinguish an isolated re-entry spike from sustained evidence? Reconstruct raw transition probabilities from saved WD predictions and run the recursion with an altered transition kernel. Step stays fixed.

| Arm | Update |
|---|---|
| WD | Frozen reference |
| Hold | Halve both transition rates |
| Clear | Halve re-entry |
| Repeat | Weight re-entry by the preceding re-entry score |
| Agree | Weight re-entry by current persistence, correction by absence of re-entry |
| Contrast | Gate transitions by the relative odds of re-entry and correction |
| Confirm | Gate re-entry by previous and current persistence |
| Adaptive | Keep corrections, suppress re-entry after a predicted correction |

| Parameter | Value |
|---|---|
| Training | None. Independent WD 0.01 detectors, seed 43 |
| History | Ordered retained positions only. Original text context preserved. Labels for metrics only |
| Reconstruction | Infer re-entry from WD mass balance. Fall back to zero below 1e-6 recovered mass. Require raw replay error below 0.001 |
| Decision | VAL only. Require +2 pp overall, +2.5 pp post and at most 0.5 pp pre loss on Prefix. No TEST |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Hold | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Clear | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repeat | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Agree | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Contrast | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Confirm | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Adaptive | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Hold | 86.925 | 89.125 | 74.904 | 69.128 | 92.744 |
| Clear | 86.917 | 88.708 | 74.457 | 68.961 | 92.775 |
| Repeat | 87.064 | 88.389 | 73.246 | 68.629 | 92.521 |
| Agree | 87.205 | 88.917 | 72.630 | 69.070 | 91.777 |
| Contrast | 86.008 | 88.803 | 72.055 | 69.116 | 91.772 |
| Confirm | 80.967 | 88.806 | 73.142 | 66.965 | 92.578 |
| Adaptive | 86.677 | 88.889 | 74.238 | 68.650 | 92.568 |
