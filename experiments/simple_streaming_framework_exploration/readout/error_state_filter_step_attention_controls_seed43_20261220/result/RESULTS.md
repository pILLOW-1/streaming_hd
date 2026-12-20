# Step attention controls on Qwen VAL

No TEST evaluation. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 90.002 |  | 90.002 |
| E1 |  | 89.960 |  | 89.960 |
| E2 |  | 89.995 |  | 89.995 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 92.625 |  | 92.625 |
| E1 |  | 92.738 |  | 92.738 |
| E2 |  | 92.629 |  | 92.629 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 86.500 |  | 86.500 |
| E1 |  | 86.253 |  | 86.253 |
| E2 |  | 86.480 |  | 86.480 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 93.432 |  | 93.432 |
| E1 |  | 93.597 |  | 93.597 |
| E2 |  | 93.441 |  | 93.441 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 86.928 |  | 86.928 |
| E1 |  | 86.701 |  | 86.701 |
| E2 |  | 86.907 |  | 86.907 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 88.896 |  | 88.896 |
| E1 |  | 88.899 |  | 88.899 |
| E2 |  | 88.892 |  | 88.892 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 88.092 |  | 88.092 |
| E1 |  | 87.905 |  | 87.905 |
| E2 |  | 88.113 |  | 88.113 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 89.080 |  | 89.080 |
| E1 |  | 89.126 |  | 89.126 |
| E2 |  | 89.070 |  | 89.070 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 93.795 |  | 93.795 |
| E1 |  | 93.815 |  | 93.815 |
| E2 |  | 93.790 |  | 93.790 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 66.256 |  | 66.256 |
| E1 |  | 66.182 |  | 66.182 |
| E2 |  | 66.255 |  | 66.255 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 |  | 3/7 |  |
| E1 |  | 3/7 |  |
| E2 |  | 3/7 |  |
