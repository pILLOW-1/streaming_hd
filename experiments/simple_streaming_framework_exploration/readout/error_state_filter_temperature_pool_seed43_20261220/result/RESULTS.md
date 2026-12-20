# Temperature pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 91.971 | 89.115 |  | 90.543 |
| E2 | 91.976 | 89.698 |  | 90.837 |
| E3 | 91.683 | 89.469 |  | 90.576 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 92.886 | 91.976 |  | 92.431 |
| E2 | 92.834 | 91.813 |  | 92.323 |
| E3 | 92.811 | 92.051 |  | 92.431 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.380 | 84.983 |  | 85.182 |
| E2 | 85.799 | 86.644 |  | 86.221 |
| E3 | 83.556 | 85.739 |  | 84.648 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.376 | 92.573 |  | 93.475 |
| E2 | 94.050 | 92.157 |  | 93.104 |
| E3 | 94.422 | 92.702 |  | 93.562 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.594 | 85.977 |  | 86.286 |
| E2 | 87.339 | 87.466 |  | 87.403 |
| E3 | 85.560 | 86.534 |  | 86.047 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.621 | 89.706 |  | 87.664 |
| E2 | 86.404 | 88.870 |  | 87.637 |
| E3 | 85.607 | 89.278 |  | 87.442 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.762 | 87.010 |  | 85.886 |
| E2 | 83.640 | 86.794 |  | 85.217 |
| E3 | 84.449 | 87.165 |  | 85.807 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.707 | 90.468 |  | 88.088 |
| E2 | 86.680 | 89.457 |  | 88.068 |
| E3 | 85.723 | 89.875 |  | 87.799 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.856 | 94.745 |  | 94.800 |
| E2 | 95.389 | 94.170 |  | 94.780 |
| E3 | 94.365 | 94.557 |  | 94.461 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 51.754 | 69.440 |  | 60.597 |
| E2 | 53.450 | 67.554 |  | 60.502 |
| E3 | 53.488 | 68.047 |  | 60.767 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 93.627 | 90.021 |  | 91.824 |
| E2 | 94.182 | 90.190 |  | 92.186 |
| E3 | 94.162 | 89.904 |  | 92.033 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.345 | 92.830 |  | 93.588 |
| E2 | 94.775 | 92.434 |  | 93.604 |
| E3 | 94.959 | 92.501 |  | 93.730 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 87.497 | 86.271 |  | 86.884 |
| E2 | 89.131 | 87.194 |  | 88.163 |
| E3 | 87.362 | 86.438 |  | 86.900 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.064 | 93.575 |  | 94.319 |
| E2 | 95.333 | 92.966 |  | 94.150 |
| E3 | 95.723 | 93.290 |  | 94.506 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 88.821 | 86.836 |  | 87.828 |
| E2 | 90.335 | 87.702 |  | 89.018 |
| E3 | 88.943 | 86.870 |  | 87.907 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.810 | 88.714 |  | 87.262 |
| E2 | 86.309 | 89.670 |  | 87.989 |
| E3 | 86.023 | 89.169 |  | 87.596 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 87.620 | 87.537 |  | 87.579 |
| E2 | 85.497 | 88.127 |  | 86.812 |
| E3 | 87.340 | 87.900 |  | 87.620 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.630 | 88.982 |  | 87.306 |
| E2 | 86.390 | 90.022 |  | 88.206 |
| E3 | 85.892 | 89.458 |  | 87.675 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.465 | 93.798 |  | 92.132 |
| E2 | 90.954 | 94.525 |  | 92.740 |
| E3 | 90.854 | 94.264 |  | 92.559 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 57.454 | 65.215 |  | 61.334 |
| E2 | 58.016 | 67.227 |  | 62.622 |
| E3 | 56.602 | 65.618 |  | 61.110 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 5/5 | 5/5 |  |
| E2 | 4/4 | 4/4 |  |
| E3 | 5/5 | 3/3 |  |
