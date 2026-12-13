# Fresh error pulse

Does an unresolved state dominated by a new error warrant an immediate recovery discount? The preceding fresh share is q / p at the previous retained step, zero without history. Subtract the indicated signal from the inherited log odds of [Residual](../instant_flux_readout_seed43_20261213/). Do not write the adjustment back. Prefix is at least the new Step probability.

| Arm | Signal |
|---|---|
| WD | Frozen reference |
| Residual | Zero |
| Share | Fresh share |
| Raw | Previous q |
| Excess | Positive increase in fresh share |
| Second | Fresh share delayed one extra step |
| Opposite | Negative fresh share |
| Carry | Raw with Step adjustment |
| Joint | Share with Step adjustment |
| Flip | Share applied to WD inherited log odds directly |
| Weak | Quarter share |

The Step adjustment adds .35 asinh(8 times previous (p - q) times (1 - rho/2)) to Step log odds.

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
| Share | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Raw | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Excess | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Second | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Opposite | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Carry | 94.402 | 89.603 | 84.176 | 81.188 | 93.621 |
| Joint | 94.402 | 89.603 | 84.176 | 81.188 | 93.621 |
| Flip | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Weak | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Residual | 87.017 | 89.046 | 74.932 | 68.821 | 92.822 |
| Share | 86.911 | 88.911 | 74.645 | 68.949 | 92.707 |
| Raw | 86.994 | 89.000 | 74.806 | 68.890 | 92.762 |
| Excess | 86.952 | 88.929 | 74.772 | 68.862 | 92.778 |
| Second | 86.918 | 88.967 | 74.646 | 68.981 | 92.658 |
| Opposite | 86.961 | 88.880 | 75.106 | 68.638 | 92.828 |
| Carry | 86.994 | 88.999 | 74.806 | 68.890 | 92.763 |
| Joint | 86.911 | 88.910 | 74.645 | 68.949 | 92.708 |
| Flip | 86.583 | 88.759 | 73.807 | 68.679 | 92.374 |
| Weak | 87.007 | 89.033 | 74.869 | 68.859 | 92.802 |
