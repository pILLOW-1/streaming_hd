# Conditional token ridge on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| New | 94.548 | 90.248 | 84.744 |  |  |
| Old | 94.423 | 90.108 | 84.354 |  |  |
| Separate | 94.548 | 90.248 | 84.744 |  |  |
| Protected | 94.548 | 90.248 | 84.744 |  |  |
| Orthogonal | 94.548 | 90.248 | 84.744 |  |  |
| Balanced | 94.548 | 90.248 | 84.744 |  |  |
| Strong | 94.533 | 90.238 | 84.839 |  |  |
| Marginal | 94.548 | 90.248 | 84.744 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| New | 87.005 | 88.919 | 75.091 |  |  |
| Old | 86.914 | 89.003 | 75.198 |  |  |
| Separate | 86.902 | 88.867 | 75.327 |  |  |
| Protected | 86.905 | 88.874 | 75.324 |  |  |
| Orthogonal | 86.913 | 88.838 | 75.063 |  |  |
| Balanced | 86.973 | 88.931 | 75.400 |  |  |
| Strong | 86.607 | 88.533 | 75.197 |  |  |
| Marginal | 86.905 | 88.881 | 75.170 |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 |  |  |
| Residual | 95.749 | 93.483 | 89.889 |  |  |
| New | 95.891 | 93.582 | 90.034 |  |  |
| Old | 95.749 | 93.483 | 89.889 |  |  |
| Separate | 95.891 | 93.582 | 90.034 |  |  |
| Protected | 95.891 | 93.582 | 90.034 |  |  |
| Orthogonal | 95.891 | 93.582 | 90.034 |  |  |
| Balanced | 95.891 | 93.582 | 90.034 |  |  |
| Strong | 95.891 | 93.544 | 90.008 |  |  |
| Marginal | 95.891 | 93.582 | 90.034 |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 |  |  |
| Residual | 91.519 | 93.847 | 93.376 |  |  |
| New | 91.382 | 93.526 | 93.115 |  |  |
| Old | 91.354 | 93.734 | 93.596 |  |  |
| Separate | 91.217 | 93.407 | 93.326 |  |  |
| Protected | 91.220 | 93.413 | 93.322 |  |  |
| Orthogonal | 91.266 | 93.430 | 93.194 |  |  |
| Balanced | 91.380 | 93.527 | 93.668 |  |  |
| Strong | 90.819 | 92.889 | 92.722 |  |  |
| Marginal | 91.263 | 93.487 | 93.360 |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 |  |  |
| Residual | 89.988 | 87.083 | 83.158 |  |  |
| New | 90.058 | 87.261 | 83.600 |  |  |
| Old | 89.988 | 87.083 | 83.158 |  |  |
| Separate | 90.058 | 87.261 | 83.600 |  |  |
| Protected | 90.058 | 87.261 | 83.600 |  |  |
| Orthogonal | 90.058 | 87.261 | 83.600 |  |  |
| Balanced | 90.058 | 87.261 | 83.600 |  |  |
| Strong | 89.994 | 87.275 | 83.722 |  |  |
| Marginal | 90.058 | 87.261 | 83.600 |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 |  |  |
| Residual | 59.596 | 66.854 | 65.184 |  |  |
| New | 60.345 | 67.626 | 65.563 |  |  |
| Old | 59.869 | 67.134 | 65.474 |  |  |
| Separate | 60.615 | 67.881 | 65.814 |  |  |
| Protected | 60.620 | 67.895 | 65.811 |  |  |
| Orthogonal | 60.399 | 67.616 | 65.479 |  |  |
| Balanced | 60.133 | 67.688 | 65.744 |  |  |
| Strong | 60.953 | 68.401 | 65.933 |  |  |
| Marginal | 60.362 | 67.594 | 65.556 |  |  |

## return vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -1.005 | -0.076 | -0.130 |  |  |
| New | -1.312 | -0.877 | -0.257 |  |  |
| Old | -0.412 | +0.013 | -0.192 |  |  |
| Separate | -0.780 | -0.807 | -0.319 |  |  |
| Protected | -0.781 | -0.826 | -0.323 |  |  |
| Orthogonal | -0.335 | -0.523 | -0.184 |  |  |
| Balanced | -0.772 | -0.605 | -0.284 |  |  |
| Strong | -1.435 | -1.614 | -0.526 |  |  |
| Marginal | -0.542 | -0.240 | -0.238 |  |  |

## persist vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.342 | -0.087 | +1.108 |  |  |
| New | +0.254 | +0.142 | +1.162 |  |  |
| Old | +0.673 | +0.494 | +1.430 |  |  |
| Separate | +0.591 | +0.712 | +1.472 |  |  |
| Protected | +0.596 | +0.710 | +1.468 |  |  |
| Orthogonal | +0.377 | +0.536 | +1.262 |  |  |
| Balanced | +0.032 | +0.502 | +1.397 |  |  |
| Strong | +0.621 | +0.872 | +1.286 |  |  |
| Marginal | +0.473 | +0.567 | +1.429 |  |  |

## persist vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -0.734 | +0.448 | -0.121 |  |  |
| New | -0.491 | -0.439 | -0.486 |  |  |
| Old | -0.157 | +0.207 | -0.264 |  |  |
| Separate | +0.167 | -0.617 | -0.612 |  |  |
| Protected | +0.163 | -0.587 | -0.619 |  |  |
| Orthogonal | +0.185 | -0.456 | -0.129 |  |  |
| Balanced | -0.818 | -0.595 | -0.773 |  |  |
| Strong | +0.210 | -1.519 | -1.152 |  |  |
| Marginal | +0.050 | +0.032 | -0.310 |  |  |

## return vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.279 | +0.052 | +1.162 |  |  |
| New | -0.323 | +0.074 | +1.494 |  |  |
| Old | -0.557 | +0.666 | +1.749 |  |  |
| Separate | -1.151 | +0.744 | +2.045 |  |  |
| Protected | -1.143 | +0.718 | +2.048 |  |  |
| Orthogonal | -1.117 | +0.657 | +1.359 |  |  |
| Balanced | -0.473 | +0.653 | +2.236 |  |  |
| Strong | -1.463 | +0.912 | +2.179 |  |  |
| Marginal | -1.103 | +0.692 | +1.744 |  |  |

Pairs compare positions with prior Prefix error and no current Step error. Return and repair are opposite flips. Persist and recovered denote unchanged states. These are descriptive comparisons on reused VAL splits.

## What drives the change in post-error ranking?

Entries are contributions to the total change in Prefix A_post versus WD, in pp. Divide the change in correctly ordered pairs (ties count half) by the number of all post-error pairs. All negatives are recovered. Positive groups cover persistence, re-entry without a new Step error, and all remaining positives (new Step error or Prefix positive without previous error history). Use the [saved WD decomposition](../../state_pair_attribution_seed43_20261213/result/) for denominators.

### Persistence

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.078 | +0.099 | +0.665 |  |  |
| New | +0.067 | -0.071 | +0.631 |  |  |
| Old | +0.352 | +0.286 | +0.839 |  |  |
| Separate | +0.355 | +0.130 | +0.800 |  |  |
| Protected | +0.358 | +0.138 | +0.797 |  |  |
| Orthogonal | +0.239 | +0.100 | +0.759 |  |  |
| Balanced | -0.107 | +0.042 | +0.724 |  |  |
| Strong | +0.379 | -0.076 | +0.586 |  |  |
| Marginal | +0.272 | +0.265 | +0.830 |  |  |

### Re-entry

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.000 | +0.000 | +0.099 |  |  |
| New | -0.102 | -0.016 | +0.124 |  |  |
| Old | -0.100 | +0.020 | +0.148 |  |  |
| Separate | -0.203 | +0.006 | +0.171 |  |  |
| Protected | -0.202 | +0.005 | +0.171 |  |  |
| Orthogonal | -0.180 | +0.009 | +0.114 |  |  |
| Balanced | -0.102 | +0.007 | +0.189 |  |  |
| Strong | -0.277 | -0.006 | +0.178 |  |  |
| Marginal | -0.187 | +0.016 | +0.147 |  |  |

### Remaining

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.004 | -0.037 | +0.142 |  |  |
| New | +0.867 | +0.922 | +0.529 |  |  |
| Old | +0.103 | +0.037 | +0.208 |  |  |
| Separate | +0.950 | +0.955 | +0.563 |  |  |
| Protected | +0.951 | +0.961 | +0.564 |  |  |
| Orthogonal | +0.827 | +0.716 | +0.327 |  |  |
| Balanced | +0.829 | +0.848 | +0.552 |  |  |
| Strong | +1.338 | +1.692 | +0.891 |  |  |
| Marginal | +0.764 | +0.523 | +0.300 |  |  |
