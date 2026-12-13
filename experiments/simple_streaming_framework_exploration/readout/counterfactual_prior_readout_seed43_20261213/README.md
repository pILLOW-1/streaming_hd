# Counterfactual prior readout

How much does the inherited risk k depend on yesterday's probability rather than current evidence? Freeze the transition rows, then redistribute prior post-error mass M equally between unresolved and recovered. The change in k is D = (1 - rho - eta)(M/2 - previous p). Recover eta only when the recovered contribution has coefficient above .001. Skip missing adjustments.

Use the [instant residual](../instant_flux_readout_seed43_20261213/) as reference. Add twice the adjustment below to its inherited log odds, leaving memory unchanged. Reconstruct Prefix and enforce Step at most Prefix.

| Arm | Adjustment |
|---|---|
| WD | Frozen reference |
| Residual | Zero |
| Neutral | D |
| Swap | 2D |
| Repair | Negative part of D |
| Return | Positive part of D |
| SamePrior | Change in k from previous to current transition rows evaluated at the same previous probabilities |
| Clock | D times min(1, rho + eta) |
| Joint | Clock plus .35 asinh(8 times previous p times (1 - rho/2)) on Step log odds |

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
| Residual | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Neutral | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Swap | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repair | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Return | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| SamePrior | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Clock | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Joint | 94.426 | 89.661 | 84.196 | 81.172 | 93.646 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Residual | 87.017 | 89.046 | 74.932 | 68.821 | 92.822 |
| Neutral | 87.067 | 89.244 | 74.916 | 69.036 | 92.776 |
| Swap | 87.100 | 89.267 | 74.786 | 69.062 | 92.708 |
| Repair | 87.048 | 89.186 | 74.903 | 68.856 | 92.803 |
| Return | 87.039 | 89.106 | 74.971 | 69.022 | 92.797 |
| SamePrior | 86.894 | 88.987 | 74.210 | 68.403 | 92.787 |
| Clock | 87.068 | 89.060 | 74.916 | 69.036 | 92.779 |
| Joint | 87.068 | 89.061 | 74.916 | 69.036 | 92.782 |
