# Sustained error support

Separate evidence of sustained error generation from immediate repair risk. Let f be previous q/p (zero before the first retained step), recent its EMA with gain .3, old its one-step delayed EMA with gain .08. All EMA states start at zero. Add the following to the inherited log odds of [Residual](../instant_flux_readout_seed43_20261213/), without feeding the adjustment into memory. Enforce Prefix at least Step.

| Arm | Adjustment |
|---|---|
| WD | Frozen reference |
| Residual | Zero |
| Long | 3 old |
| Short | 3 recent |
| Old | 3 old minus f |
| Split | 3 recent minus f |
| Echo | 3 (recent minus old) |
| Repeated | 5 times preceding EMA of min(current q, preceding p), gain .12 |
| Persistent | Split times preceding EMA of p, gain .12 |
| Onset | Echo minus f |
| Joint | Split plus .35 asinh(8 times previous (p - q) times (1 - rho/2)) on Step log odds |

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
| Long | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Short | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Old | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Split | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Echo | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repeated | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Persistent | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Onset | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Joint | 94.402 | 89.603 | 84.176 | 81.188 | 93.621 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Residual | 87.017 | 89.046 | 74.932 | 68.821 | 92.822 |
| Long | 87.098 | 88.801 | 75.314 | 68.084 | 92.850 |
| Short | 86.667 | 88.032 | 75.309 | 68.184 | 92.799 |
| Old | 87.098 | 88.729 | 75.045 | 68.225 | 92.757 |
| Split | 86.913 | 88.431 | 75.254 | 68.380 | 92.859 |
| Echo | 86.717 | 88.393 | 74.976 | 68.902 | 92.793 |
| Repeated | 87.022 | 89.157 | 75.301 | 68.256 | 92.774 |
| Persistent | 87.022 | 89.072 | 75.096 | 68.607 | 92.827 |
| Onset | 86.763 | 88.726 | 74.821 | 69.079 | 92.811 |
| Joint | 86.913 | 88.431 | 75.254 | 68.380 | 92.859 |
