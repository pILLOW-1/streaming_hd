# Residual evidence aggregation on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.119 |  | 90.119 |
| E2 |  | 90.118 |  | 90.118 |
| E3 |  | 90.143 |  | 90.143 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.639 |  | 92.639 |
| E2 |  | 92.638 |  | 92.638 |
| E3 |  | 92.668 |  | 92.668 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.480 |  | 86.480 |
| E2 |  | 86.479 |  | 86.479 |
| E3 |  | 86.496 |  | 86.496 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.168 |  | 93.168 |
| E2 |  | 93.166 |  | 93.166 |
| E3 |  | 93.201 |  | 93.201 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.352 |  | 87.352 |
| E2 |  | 87.352 |  | 87.352 |
| E3 |  | 87.368 |  | 87.368 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.568 |  | 90.568 |
| E2 |  | 90.563 |  | 90.563 |
| E3 |  | 90.555 |  | 90.555 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.849 |  | 88.849 |
| E2 |  | 88.847 |  | 88.847 |
| E3 |  | 88.885 |  | 88.885 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 91.055 |  | 91.055 |
| E2 |  | 91.048 |  | 91.048 |
| E3 |  | 91.027 |  | 91.027 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 95.028 |  | 95.028 |
| E2 |  | 95.023 |  | 95.023 |
| E3 |  | 95.018 |  | 95.018 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 72.632 |  | 72.632 |
| E2 |  | 72.624 |  | 72.624 |
| E3 |  | 72.605 |  | 72.605 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.091 |  | 90.091 |
| E2 |  | 90.089 |  | 90.089 |
| E3 |  | 90.173 |  | 90.173 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.757 |  | 92.757 |
| E2 |  | 92.756 |  | 92.756 |
| E3 |  | 92.820 |  | 92.820 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.534 |  | 86.534 |
| E2 |  | 86.530 |  | 86.530 |
| E3 |  | 86.640 |  | 86.640 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.462 |  | 93.462 |
| E2 |  | 93.459 |  | 93.459 |
| E3 |  | 93.513 |  | 93.513 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.071 |  | 87.071 |
| E2 |  | 87.068 |  | 87.068 |
| E3 |  | 87.180 |  | 87.180 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.904 |  | 88.904 |
| E2 |  | 88.905 |  | 88.905 |
| E3 |  | 88.918 |  | 88.918 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.752 |  | 87.752 |
| E2 |  | 87.767 |  | 87.767 |
| E3 |  | 87.848 |  | 87.848 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.167 |  | 89.167 |
| E2 |  | 89.165 |  | 89.165 |
| E3 |  | 89.163 |  | 89.163 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.677 |  | 93.677 |
| E2 |  | 93.673 |  | 93.673 |
| E3 |  | 93.681 |  | 93.681 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 66.848 |  | 66.848 |
| E2 |  | 66.868 |  | 66.868 |
| E3 |  | 66.906 |  | 66.906 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 |  | 8/8 |  |
| E2 |  | 8/8 |  |
| E3 |  | 8/8 |  |
