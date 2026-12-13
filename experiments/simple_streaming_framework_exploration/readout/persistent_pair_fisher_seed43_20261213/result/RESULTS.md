# Persistent pair Fisher on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| Stable | 94.423 | 90.108 | 84.354 |  |  |
| Repair | 94.423 | 90.108 | 84.354 |  |  |
| Both | 94.423 | 90.108 | 84.354 |  |  |
| Mild | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.192 | 90.033 | 84.129 |  |  |
| StepOnly | 94.192 | 90.033 | 84.129 |  |  |
| Full | 94.423 | 90.108 | 84.354 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| Stable | 86.472 | 87.909 | 75.284 |  |  |
| Repair | 84.115 | 88.372 | 62.149 |  |  |
| Both | 86.407 | 88.497 | 74.362 |  |  |
| Mild | 87.052 | 89.073 | 75.148 |  |  |
| Joint | 86.457 | 88.510 | 74.362 |  |  |
| StepOnly | 87.017 | 89.038 | 74.933 |  |  |
| Full | 86.260 | 89.089 | 75.182 |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 |  |  |
| Residual | 95.749 | 93.483 | 89.889 |  |  |
| Stable | 95.749 | 93.483 | 89.889 |  |  |
| Repair | 95.749 | 93.483 | 89.889 |  |  |
| Both | 95.749 | 93.483 | 89.889 |  |  |
| Mild | 95.749 | 93.483 | 89.889 |  |  |
| Joint | 96.004 | 93.849 | 89.945 |  |  |
| StepOnly | 96.004 | 93.849 | 89.945 |  |  |
| Full | 95.749 | 93.483 | 89.889 |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 |  |  |
| Residual | 91.519 | 93.847 | 93.376 |  |  |
| Stable | 90.726 | 92.341 | 94.405 |  |  |
| Repair | 88.571 | 93.150 | 90.747 |  |  |
| Both | 90.680 | 93.150 | 94.609 |  |  |
| Mild | 91.508 | 93.868 | 93.971 |  |  |
| Joint | 90.719 | 93.164 | 94.609 |  |  |
| StepOnly | 91.519 | 93.831 | 93.376 |  |  |
| Full | 90.783 | 93.936 | 94.775 |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 |  |  |
| Residual | 89.988 | 87.083 | 83.158 |  |  |
| Stable | 89.988 | 87.083 | 83.158 |  |  |
| Repair | 89.988 | 87.083 | 83.158 |  |  |
| Both | 89.988 | 87.083 | 83.158 |  |  |
| Mild | 89.988 | 87.083 | 83.158 |  |  |
| Joint | 88.137 | 86.613 | 82.872 |  |  |
| StepOnly | 88.137 | 86.613 | 82.872 |  |  |
| Full | 89.988 | 87.083 | 83.158 |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 |  |  |
| Residual | 59.596 | 66.854 | 65.184 |  |  |
| Stable | 60.562 | 67.425 | 65.177 |  |  |
| Repair | 56.973 | 66.291 | 47.032 |  |  |
| Both | 60.385 | 66.990 | 63.659 |  |  |
| Mild | 59.911 | 66.909 | 65.199 |  |  |
| Joint | 60.497 | 67.002 | 63.659 |  |  |
| StepOnly | 59.596 | 66.882 | 65.184 |  |  |
| Full | 58.712 | 66.686 | 64.826 |  |  |

## return vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -1.005 | -0.076 | -0.130 |  |  |
| Stable | -4.082 | -1.987 | -1.465 |  |  |
| Repair | -1.352 | +0.549 | -2.542 |  |  |
| Both | -3.257 | -0.467 | -1.519 |  |  |
| Mild | -0.931 | +0.063 | -0.285 |  |  |
| Joint | -2.896 | -0.542 | -1.519 |  |  |
| StepOnly | -1.005 | -0.076 | -0.130 |  |  |
| Full | -1.847 | +0.914 | -0.606 |  |  |

## persist vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.342 | -0.087 | +1.108 |  |  |
| Stable | +2.128 | +0.736 | +1.239 |  |  |
| Repair | -4.208 | -0.350 | -21.247 |  |  |
| Both | +1.631 | +0.123 | -0.690 |  |  |
| Mild | +0.757 | -0.067 | +1.119 |  |  |
| Joint | +1.810 | +0.133 | -0.690 |  |  |
| StepOnly | +0.342 | -0.084 | +1.108 |  |  |
| Full | +0.331 | -0.180 | +0.630 |  |  |

## persist vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -0.734 | +0.448 | -0.121 |  |  |
| Stable | -2.136 | +0.066 | -2.590 |  |  |
| Repair | -0.587 | +0.875 | -10.060 |  |  |
| Both | -1.741 | +1.110 | -3.503 |  |  |
| Mild | -0.777 | +0.787 | -0.476 |  |  |
| Joint | -1.453 | +1.097 | -3.503 |  |  |
| StepOnly | -0.734 | +0.450 | -0.121 |  |  |
| Full | +0.182 | +0.675 | -1.668 |  |  |

## return vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.279 | +0.052 | +1.162 |  |  |
| Stable | -0.238 | -0.454 | +2.788 |  |  |
| Repair | -5.125 | -1.431 | -14.287 |  |  |
| Both | -0.715 | -0.873 | +1.767 |  |  |
| Mild | +0.463 | -0.246 | +1.463 |  |  |
| Joint | -0.543 | -0.947 | +1.767 |  |  |
| StepOnly | +0.279 | +0.052 | +1.162 |  |  |
| Full | -2.197 | +0.229 | +1.814 |  |  |

Pairs compare positions with prior Prefix error and no current Step error. Return and repair are opposite flips. Persist and recovered denote unchanged states. These are descriptive comparisons on reused VAL splits.
