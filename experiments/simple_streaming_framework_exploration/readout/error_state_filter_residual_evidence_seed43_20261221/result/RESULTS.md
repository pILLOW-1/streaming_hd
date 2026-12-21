# Residual evidence aggregation on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 91.601 | 90.119 |  | 90.860 |
| E2 | 91.403 | 90.118 |  | 90.761 |
| E3 | 91.691 | 90.143 |  | 90.917 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 92.575 | 92.639 |  | 92.607 |
| E2 | 92.407 | 92.638 |  | 92.522 |
| E3 | 92.661 | 92.668 |  | 92.664 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.592 | 86.480 |  | 85.536 |
| E2 | 84.179 | 86.479 |  | 85.329 |
| E3 | 84.701 | 86.496 |  | 85.599 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 93.943 | 93.168 |  | 93.555 |
| E2 | 93.962 | 93.166 |  | 93.564 |
| E3 | 94.031 | 93.201 |  | 93.616 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.366 | 87.352 |  | 86.859 |
| E2 | 85.683 | 87.352 |  | 86.518 |
| E3 | 86.459 | 87.368 |  | 86.913 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.210 | 90.568 |  | 88.389 |
| E2 | 86.163 | 90.563 |  | 88.363 |
| E3 | 86.246 | 90.555 |  | 88.400 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.730 | 88.849 |  | 86.790 |
| E2 | 85.088 | 88.847 |  | 86.967 |
| E3 | 84.839 | 88.885 |  | 86.862 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.358 | 91.055 |  | 88.706 |
| E2 | 86.270 | 91.048 |  | 88.659 |
| E3 | 86.386 | 91.027 |  | 88.706 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.115 | 95.028 |  | 95.071 |
| E2 | 95.122 | 95.023 |  | 95.072 |
| E3 | 95.138 | 95.018 |  | 95.078 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 53.552 | 72.632 |  | 63.092 |
| E2 | 53.307 | 72.624 |  | 62.965 |
| E3 | 53.633 | 72.605 |  | 63.119 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.606 | 90.091 |  | 92.349 |
| E2 | 94.422 | 90.089 |  | 92.255 |
| E3 | 94.588 | 90.173 |  | 92.380 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.237 | 92.757 |  | 93.997 |
| E2 | 95.106 | 92.756 |  | 93.931 |
| E3 | 95.220 | 92.820 |  | 94.020 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 89.226 | 86.534 |  | 87.880 |
| E2 | 88.590 | 86.530 |  | 87.560 |
| E3 | 89.197 | 86.640 |  | 87.919 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.781 | 93.462 |  | 94.621 |
| E2 | 95.750 | 93.459 |  | 94.605 |
| E3 | 95.769 | 93.513 |  | 94.641 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.681 | 87.071 |  | 88.876 |
| E2 | 89.983 | 87.068 |  | 88.525 |
| E3 | 90.640 | 87.180 |  | 88.910 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.946 | 88.904 |  | 87.425 |
| E2 | 86.637 | 88.905 |  | 87.771 |
| E3 | 85.992 | 88.918 |  | 87.455 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 87.473 | 87.752 |  | 87.612 |
| E2 | 88.143 | 87.767 |  | 87.955 |
| E3 | 87.513 | 87.848 |  | 87.681 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.794 | 89.167 |  | 87.481 |
| E2 | 86.487 | 89.165 |  | 87.826 |
| E3 | 85.841 | 89.163 |  | 87.502 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.535 | 93.677 |  | 92.106 |
| E2 | 91.134 | 93.673 |  | 92.403 |
| E3 | 90.564 | 93.681 |  | 92.122 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 57.990 | 66.848 |  | 62.419 |
| E2 | 59.246 | 66.868 |  | 63.057 |
| E3 | 58.148 | 66.906 |  | 62.527 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 9/9 | 8/8 |  |
| E2 | 13/13 | 8/8 |  |
| E3 | 9/9 | 8/8 |  |
