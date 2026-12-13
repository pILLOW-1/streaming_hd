# Within trajectory token persistence on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| Within | 94.423 | 90.108 | 84.354 |  |  |
| Global | 94.423 | 90.108 | 84.354 |  |  |
| Early | 94.423 | 90.108 | 84.354 |  |  |
| Late | 94.423 | 90.108 | 84.354 |  |  |
| Shift | 94.423 | 90.108 | 84.354 |  |  |
| Peak | 94.423 | 90.108 | 84.354 |  |  |
| Trough | 94.423 | 90.108 | 84.354 |  |  |
| Blend | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.656 | 90.231 | 84.772 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| Within | 86.590 | 88.903 | 75.351 |  |  |
| Global | 86.610 | 88.827 | 75.139 |  |  |
| Early | 86.431 | 88.906 | 75.330 |  |  |
| Late | 86.537 | 88.853 | 75.214 |  |  |
| Shift | 86.727 | 88.866 | 74.360 |  |  |
| Peak | 86.623 | 88.759 | 75.231 |  |  |
| Trough | 86.162 | 88.925 | 74.834 |  |  |
| Blend | 86.747 | 88.936 | 75.453 |  |  |
| Joint | 86.684 | 88.849 | 75.344 |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 |  |  |
| Residual | 95.749 | 93.483 | 89.889 |  |  |
| Within | 95.749 | 93.483 | 89.889 |  |  |
| Global | 95.749 | 93.483 | 89.889 |  |  |
| Early | 95.749 | 93.483 | 89.889 |  |  |
| Late | 95.749 | 93.483 | 89.889 |  |  |
| Shift | 95.749 | 93.483 | 89.889 |  |  |
| Peak | 95.749 | 93.483 | 89.889 |  |  |
| Trough | 95.749 | 93.483 | 89.889 |  |  |
| Blend | 95.749 | 93.483 | 89.889 |  |  |
| Joint | 95.972 | 93.571 | 90.077 |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 |  |  |
| Residual | 91.519 | 93.847 | 93.376 |  |  |
| Within | 90.989 | 93.747 | 94.789 |  |  |
| Global | 91.000 | 93.493 | 93.520 |  |  |
| Early | 90.858 | 93.758 | 94.685 |  |  |
| Late | 90.902 | 93.680 | 94.709 |  |  |
| Shift | 91.114 | 93.614 | 92.887 |  |  |
| Peak | 90.954 | 93.600 | 94.561 |  |  |
| Trough | 90.551 | 93.692 | 94.343 |  |  |
| Blend | 91.170 | 93.723 | 94.465 |  |  |
| Joint | 91.025 | 93.591 | 94.645 |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 |  |  |
| Residual | 89.988 | 87.083 | 83.158 |  |  |
| Within | 89.988 | 87.083 | 83.158 |  |  |
| Global | 89.988 | 87.083 | 83.158 |  |  |
| Early | 89.988 | 87.083 | 83.158 |  |  |
| Late | 89.988 | 87.083 | 83.158 |  |  |
| Shift | 89.988 | 87.083 | 83.158 |  |  |
| Peak | 89.988 | 87.083 | 83.158 |  |  |
| Trough | 89.988 | 87.083 | 83.158 |  |  |
| Blend | 89.988 | 87.083 | 83.158 |  |  |
| Joint | 90.256 | 87.238 | 83.626 |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 |  |  |
| Residual | 59.596 | 66.854 | 65.184 |  |  |
| Within | 59.793 | 66.514 | 65.076 |  |  |
| Global | 59.872 | 67.262 | 65.422 |  |  |
| Early | 59.460 | 66.480 | 65.099 |  |  |
| Late | 59.953 | 66.547 | 64.909 |  |  |
| Shift | 60.006 | 66.923 | 64.567 |  |  |
| Peak | 60.246 | 66.387 | 65.014 |  |  |
| Trough | 59.432 | 66.894 | 64.523 |  |  |
| Blend | 59.811 | 66.810 | 65.404 |  |  |
| Joint | 60.249 | 66.937 | 65.142 |  |  |

## return vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -1.005 | -0.076 | -0.130 |  |  |
| Within | -0.664 | +1.539 | -0.367 |  |  |
| Global | +0.345 | +0.069 | -0.275 |  |  |
| Early | -0.132 | +1.299 | -0.489 |  |  |
| Late | -1.061 | +1.602 | -0.318 |  |  |
| Shift | -2.013 | +0.397 | -0.062 |  |  |
| Peak | -1.117 | +1.469 | -0.647 |  |  |
| Trough | -0.973 | +1.318 | -0.349 |  |  |
| Blend | -0.067 | +0.719 | -0.275 |  |  |
| Joint | -0.701 | +1.186 | -0.362 |  |  |

## persist vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.342 | -0.087 | +1.108 |  |  |
| Within | +0.515 | +0.523 | +1.066 |  |  |
| Global | +0.545 | +0.758 | +1.407 |  |  |
| Early | +0.010 | +0.544 | +1.108 |  |  |
| Late | +0.791 | +0.556 | +0.851 |  |  |
| Shift | +1.035 | +0.011 | +0.301 |  |  |
| Peak | +1.157 | +0.459 | +0.827 |  |  |
| Trough | +0.020 | +0.960 | +0.590 |  |  |
| Blend | +0.516 | +0.571 | +1.422 |  |  |
| Joint | +0.431 | +0.582 | +1.060 |  |  |

## persist vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | -0.734 | +0.448 | -0.121 |  |  |
| Within | -0.082 | +0.738 | -1.470 |  |  |
| Global | +0.130 | -0.070 | -0.559 |  |  |
| Early | -0.355 | +0.666 | -1.487 |  |  |
| Late | +0.306 | +0.725 | -1.470 |  |  |
| Shift | +0.555 | +0.324 | -0.287 |  |  |
| Peak | -0.043 | +1.055 | -1.657 |  |  |
| Trough | -0.323 | +0.439 | -1.611 |  |  |
| Blend | -0.086 | +0.306 | -0.930 |  |  |
| Joint | +0.004 | +0.445 | -1.494 |  |  |

## return vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.279 | +0.052 | +1.162 |  |  |
| Within | +0.660 | +0.627 | +2.952 |  |  |
| Global | -0.578 | +0.943 | +1.922 |  |  |
| Early | +1.220 | +0.182 | +2.944 |  |  |
| Late | -0.268 | +0.770 | +2.695 |  |  |
| Shift | -1.923 | +0.238 | +0.553 |  |  |
| Peak | +0.294 | -0.125 | +2.623 |  |  |
| Trough | +0.291 | +1.271 | +2.539 |  |  |
| Blend | +0.107 | +0.843 | +2.609 |  |  |
| Joint | +0.383 | +0.713 | +2.977 |  |  |

Pairs compare positions with prior Prefix error and no current Step error. Return and repair are opposite flips. Persist and recovered denote unchanged states. These are descriptive comparisons on reused VAL splits.

## What drives the change in post-error ranking?

Entries are contributions to the total change in Prefix A_post versus WD, in pp. Divide the change in correctly ordered pairs (ties count half) by the number of all post-error pairs. All negatives are recovered. Positive groups cover persistence, re-entry without a new Step error, and all remaining positives (new Step error or Prefix positive without previous error history). Use the [saved WD decomposition](../../state_pair_attribution_seed43_20261213/result/) for denominators.

### Persistence

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.078 | +0.099 | +0.665 |  |  |
| Within | +0.275 | +0.463 | +0.391 |  |  |
| Global | +0.324 | +0.320 | +0.770 |  |  |
| Early | -0.049 | +0.450 | +0.414 |  |  |
| Late | +0.488 | +0.474 | +0.258 |  |  |
| Shift | +0.663 | +0.105 | +0.134 |  |  |
| Peak | +0.640 | +0.532 | +0.208 |  |  |
| Trough | -0.038 | +0.568 | +0.070 |  |  |
| Blend | +0.275 | +0.351 | +0.711 |  |  |
| Joint | +0.242 | +0.399 | +0.382 |  |  |

### Re-entry

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.000 | +0.000 | +0.099 |  |  |
| Within | +0.071 | +0.050 | +0.249 |  |  |
| Global | -0.072 | +0.030 | +0.161 |  |  |
| Early | +0.177 | +0.032 | +0.246 |  |  |
| Late | -0.083 | +0.056 | +0.228 |  |  |
| Shift | -0.369 | +0.015 | +0.047 |  |  |
| Peak | -0.002 | +0.026 | +0.213 |  |  |
| Trough | +0.004 | +0.065 | +0.214 |  |  |
| Blend | +0.013 | +0.040 | +0.222 |  |  |
| Joint | +0.029 | +0.046 | +0.252 |  |  |

### Remaining

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Residual | +0.004 | -0.037 | +0.142 |  |  |
| Within | -0.067 | -0.790 | +0.157 |  |  |
| Global | +0.107 | +0.121 | +0.212 |  |  |
| Early | -0.181 | -0.793 | +0.161 |  |  |
| Late | +0.035 | -0.774 | +0.145 |  |  |
| Shift | +0.200 | +0.012 | +0.108 |  |  |
| Peak | +0.095 | -0.963 | +0.314 |  |  |
| Trough | -0.046 | -0.530 | -0.040 |  |  |
| Blend | +0.009 | -0.372 | +0.193 |  |  |
| Joint | +0.466 | -0.299 | +0.229 |  |  |
