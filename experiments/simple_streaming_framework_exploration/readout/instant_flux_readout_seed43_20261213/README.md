# Instant flux readout

Keep the Boundary memory from the directional lag study. Let h be its inherited probability after the update, k the WD risk conditional on no new error. Add twice the signed change below to the log odds of h for the current prediction only. Preserve q and write the unadjusted Boundary probability to memory. Reset all lags at trajectory boundaries.

| Configuration | Signed change |
|---|---|
| WD | Frozen reference |
| Boundary | Zero |
| Flux | k minus previous WD Prefix probability |
| Strong | Twice Flux |
| Rate | k minus previous k, zero on the first step |
| Residual | k minus h |
| Event | Previous WD Prefix probability times the drop in correction probability |
| Aligned | Sum of Flux and Event when their signs agree, zero otherwise |
| Reverse | Negative Flux |

| Training parameter | Setting |
|---|---|
| Fit | Frozen WD 0.01 per domain, seed 43, no refit |
| History | Ordered retained_original_step_ids only |
| Evaluation | Reused VAL only, labels for metrics only, no TEST or replay. Compare Step and Prefix overall and pre/post against WD. |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Boundary | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Flux | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Strong | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Rate | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Residual | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Event | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Aligned | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Reverse | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Boundary | 87.035 | 89.081 | 75.373 | 68.675 | 92.826 |
| Flux | 86.934 | 89.036 | 74.653 | 68.314 | 92.817 |
| Strong | 86.584 | 88.943 | 73.333 | 67.482 | 92.742 |
| Rate | 86.952 | 88.984 | 74.737 | 68.239 | 92.857 |
| Residual | 87.017 | 89.046 | 74.932 | 68.821 | 92.822 |
| Event | 87.019 | 89.048 | 75.051 | 68.451 | 92.825 |
| Aligned | 86.799 | 88.964 | 74.097 | 67.867 | 92.758 |
| Reverse | 86.970 | 89.079 | 75.100 | 68.235 | 92.768 |
