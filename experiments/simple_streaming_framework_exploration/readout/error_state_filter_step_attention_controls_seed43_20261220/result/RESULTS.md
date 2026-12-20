# Step attention controls on Qwen VAL

No TEST evaluation. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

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
