# Residual evidence aggregation on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

Selected E3 inverse temperatures are Logic 0.04103, Factuality 0.06757, Science 0.02963.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | +0.197 | -0.007 | -0.014 | +0.059 |
| E2 | -0.001 | -0.008 | -0.019 | -0.009 |
| E3 | +0.286 | +0.017 | -0.001 | +0.101 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | +0.019 | -0.019 | +0.158 | +0.052 |
| E2 | -0.029 | -0.025 | +0.128 | +0.025 |
| E3 | +0.054 | -0.033 | +0.117 | +0.046 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 91.601 | 90.119 | 87.366 | 89.695 |
| E2 | 91.403 | 90.118 | 87.361 | 89.628 |
| E3 | 91.691 | 90.143 | 87.379 | 89.738 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 92.575 | 92.639 | 89.337 | 91.517 |
| E2 | 92.407 | 92.638 | 89.334 | 91.460 |
| E3 | 92.661 | 92.668 | 89.350 | 91.560 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.592 | 86.480 | 85.310 | 85.461 |
| E2 | 84.179 | 86.479 | 85.304 | 85.320 |
| E3 | 84.701 | 86.496 | 85.324 | 85.507 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 93.943 | 93.168 | 91.571 | 92.894 |
| E2 | 93.962 | 93.166 | 91.561 | 92.896 |
| E3 | 94.031 | 93.201 | 91.576 | 92.936 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.366 | 87.352 | 86.192 | 86.637 |
| E2 | 85.683 | 87.352 | 86.188 | 86.408 |
| E3 | 86.459 | 87.368 | 86.207 | 86.678 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.210 | 90.568 | 77.692 | 84.824 |
| E2 | 86.163 | 90.563 | 77.663 | 84.796 |
| E3 | 86.246 | 90.555 | 77.651 | 84.817 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.730 | 88.849 | 75.643 | 83.074 |
| E2 | 85.088 | 88.847 | 75.697 | 83.211 |
| E3 | 84.839 | 88.885 | 75.712 | 83.145 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.358 | 91.055 | 77.841 | 85.085 |
| E2 | 86.270 | 91.048 | 77.806 | 85.041 |
| E3 | 86.386 | 91.027 | 77.793 | 85.068 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.115 | 95.028 | 95.201 | 95.115 |
| E2 | 95.122 | 95.023 | 95.291 | 95.145 |
| E3 | 95.138 | 95.018 | 95.273 | 95.143 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 53.552 | 72.632 | 64.720 | 63.635 |
| E2 | 53.307 | 72.624 | 64.603 | 63.511 |
| E3 | 53.633 | 72.605 | 64.596 | 63.611 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.606 | 90.091 | 84.332 | 89.677 |
| E2 | 94.422 | 90.089 | 84.325 | 89.612 |
| E3 | 94.588 | 90.173 | 84.336 | 89.699 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.237 | 92.757 | 86.241 | 91.412 |
| E2 | 95.106 | 92.756 | 86.235 | 91.365 |
| E3 | 95.220 | 92.820 | 86.246 | 91.429 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 89.226 | 86.534 | 82.331 | 86.030 |
| E2 | 88.590 | 86.530 | 82.322 | 85.814 |
| E3 | 89.197 | 86.640 | 82.334 | 86.057 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.781 | 93.462 | 89.811 | 93.018 |
| E2 | 95.750 | 93.459 | 89.787 | 92.999 |
| E3 | 95.769 | 93.513 | 89.820 | 93.034 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.681 | 87.071 | 83.148 | 86.966 |
| E2 | 89.983 | 87.068 | 83.145 | 86.732 |
| E3 | 90.640 | 87.180 | 83.152 | 86.990 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.946 | 88.904 | 74.440 | 83.097 |
| E2 | 86.637 | 88.905 | 74.586 | 83.376 |
| E3 | 85.992 | 88.918 | 74.575 | 83.162 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 87.473 | 87.752 | 71.304 | 82.176 |
| E2 | 88.143 | 87.767 | 71.540 | 82.483 |
| E3 | 87.513 | 87.848 | 71.542 | 82.301 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.794 | 89.167 | 74.715 | 83.225 |
| E2 | 86.487 | 89.165 | 74.853 | 83.502 |
| E3 | 85.841 | 89.163 | 74.841 | 83.282 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.535 | 93.677 | 93.599 | 92.604 |
| E2 | 91.134 | 93.673 | 93.824 | 92.877 |
| E3 | 90.564 | 93.681 | 93.816 | 92.687 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 57.990 | 66.848 | 64.312 | 63.050 |
| E2 | 59.246 | 66.868 | 64.417 | 63.510 |
| E3 | 58.148 | 66.906 | 64.405 | 63.153 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 9/9 | 8/8 | 3/3 |
| E2 | 13/13 | 8/8 | 3/3 |
| E3 | 9/9 | 8/8 | 3/3 |
