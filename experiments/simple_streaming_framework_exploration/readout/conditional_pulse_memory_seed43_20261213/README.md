# Conditional pulse memory

Separate the new-error pulse q from inherited risk k = (p - q)/(1 - q). Smooth k within each trajectory and reconstruct Prefix as u + (1 - u) times the filtered risk. Test whether recent Step activity predicts independent errors or repeated evidence.

| Configuration | Rule |
|---|---|
| WD | Frozen current-step filter |
| Pulse | EMA of k with current weight 0.25 |
| Legacy | 0.25 k plus 0.75 previous EMA of p, zero at start |
| Odds | Smooth log odds of k, then sigmoid |
| Fast | Current weight 0.55 |
| Slow | Current weight 0.08 |
| Cluster | Pulse with half the preceding EMA of asinh(32q) added to Step logit |
| Surprise | Reverse the Cluster adjustment |
| Conflict | Pulse with half the difference between previous asinh(8p) and Cluster history added to Step logit |

| Training parameter | Setting |
|---|---|
| Fit | Frozen WD 0.01 per domain, seed 43, no refit |
| History | Ordered retained_original_step_ids only, EMA starts at first observation, Cluster weight 0.35 |
| Evaluation | Reused VAL only, labels for metrics only, no TEST or replay. Compare Step and Prefix overall and pre/post against WD. |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Pulse | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Legacy | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Odds | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Fast | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Slow | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Cluster | 94.522 | 89.471 | 84.180 | 80.556 | 93.446 |
| Surprise | 94.116 | 89.936 | 83.979 | 80.455 | 93.179 |
| Conflict | 94.263 | 89.792 | 83.821 | 80.970 | 93.527 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Pulse | 86.794 | 88.689 | 74.868 | 69.362 | 92.110 |
| Legacy | 86.904 | 89.029 | 75.115 | 69.195 | 92.336 |
| Odds | 86.687 | 87.273 | 74.828 | 69.388 | 91.373 |
| Fast | 86.857 | 88.931 | 74.655 | 69.172 | 92.489 |
| Slow | 86.426 | 87.974 | 74.945 | 69.460 | 90.967 |
| Cluster | 86.814 | 88.698 | 75.108 | 69.254 | 92.193 |
| Surprise | 86.766 | 88.603 | 74.689 | 69.424 | 92.025 |
| Conflict | 86.807 | 88.714 | 74.934 | 69.201 | 92.137 |
