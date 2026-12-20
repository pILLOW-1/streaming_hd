# Step attention controls on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 92.397 | 88.954 |  | 90.676 |
| E1 | 92.363 | 88.973 |  | 90.668 |
| E2 | 92.384 | 88.957 |  | 90.670 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.389 | 91.360 |  | 92.374 |
| E1 | 93.368 | 91.582 |  | 92.475 |
| E2 | 93.372 | 91.381 |  | 92.376 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.254 | 85.480 |  | 85.367 |
| E1 | 85.126 | 85.204 |  | 85.165 |
| E2 | 85.269 | 85.455 |  | 85.362 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.946 | 92.095 |  | 93.520 |
| E1 | 94.961 | 92.366 |  | 93.663 |
| E2 | 94.927 | 92.117 |  | 93.522 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 86.700 | 86.104 |  | 86.402 |
| E1 | 86.556 | 85.893 |  | 86.224 |
| E2 | 86.697 | 86.088 |  | 86.392 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.529 | 88.319 |  | 86.924 |
| E1 | 85.530 | 88.419 |  | 86.974 |
| E2 | 85.527 | 88.328 |  | 86.927 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 84.938 | 85.992 |  | 85.465 |
| E1 | 84.883 | 86.023 |  | 85.453 |
| E2 | 84.934 | 86.039 |  | 85.487 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.588 | 88.976 |  | 87.282 |
| E1 | 85.594 | 89.096 |  | 87.345 |
| E2 | 85.587 | 88.974 |  | 87.281 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.570 | 93.461 |  | 94.016 |
| E1 | 94.570 | 93.584 |  | 94.077 |
| E2 | 94.580 | 93.461 |  | 94.021 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 52.371 | 67.635 |  | 60.003 |
| E1 | 52.375 | 67.644 |  | 60.009 |
| E2 | 52.326 | 67.681 |  | 60.004 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.038 | 90.002 |  | 92.020 |
| E1 | 94.008 | 89.960 |  | 91.984 |
| E2 | 94.035 | 89.995 |  | 92.015 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.831 | 92.625 |  | 93.728 |
| E1 | 94.811 | 92.738 |  | 93.774 |
| E2 | 94.831 | 92.629 |  | 93.730 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 87.280 | 86.500 |  | 86.890 |
| E1 | 87.160 | 86.253 |  | 86.706 |
| E2 | 87.246 | 86.480 |  | 86.863 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 95.614 | 93.432 |  | 94.523 |
| E1 | 95.613 | 93.597 |  | 94.605 |
| E2 | 95.612 | 93.441 |  | 94.527 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 88.770 | 86.928 |  | 87.849 |
| E1 | 88.643 | 86.701 |  | 87.672 |
| E2 | 88.761 | 86.907 |  | 87.834 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.900 | 88.896 |  | 87.398 |
| E1 | 85.896 | 88.899 |  | 87.398 |
| E2 | 85.875 | 88.892 |  | 87.383 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 86.785 | 88.092 |  | 87.438 |
| E1 | 86.796 | 87.905 |  | 87.350 |
| E2 | 86.745 | 88.113 |  | 87.429 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.812 | 89.080 |  | 87.446 |
| E1 | 85.807 | 89.126 |  | 87.467 |
| E2 | 85.788 | 89.070 |  | 87.429 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 90.559 | 93.795 |  | 92.177 |
| E1 | 90.565 | 93.815 |  | 92.190 |
| E2 | 90.539 | 93.790 |  | 92.164 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 57.523 | 66.256 |  | 61.889 |
| E1 | 57.458 | 66.182 |  | 61.820 |
| E2 | 57.468 | 66.255 |  | 61.861 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 13/5 | 3/7 |  |
| E1 | 13/5 | 3/7 |  |
| E2 | 13/5 | 3/7 |  |
