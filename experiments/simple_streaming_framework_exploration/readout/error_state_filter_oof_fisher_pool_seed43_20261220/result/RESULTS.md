# Cross-fitted Fisher pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.125 |  | 89.125 |
| E2 |  | 88.774 |  | 88.774 |
| E3 |  | 89.868 |  | 89.868 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 91.701 |  | 91.701 |
| E2 |  | 91.440 |  | 91.440 |
| E3 |  | 92.279 |  | 92.279 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 85.404 |  | 85.404 |
| E2 |  | 84.922 |  | 84.922 |
| E3 |  | 86.386 |  | 86.386 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.429 |  | 92.429 |
| E2 |  | 92.186 |  | 92.186 |
| E3 |  | 92.870 |  | 92.870 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.126 |  | 86.126 |
| E2 |  | 85.677 |  | 85.677 |
| E3 |  | 87.144 |  | 87.144 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.380 |  | 89.380 |
| E2 |  | 89.022 |  | 89.022 |
| E3 |  | 90.124 |  | 90.124 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.840 |  | 86.840 |
| E2 |  | 86.435 |  | 86.435 |
| E3 |  | 87.981 |  | 87.981 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.098 |  | 90.098 |
| E2 |  | 89.753 |  | 89.753 |
| E3 |  | 90.730 |  | 90.730 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 94.752 |  | 94.752 |
| E2 |  | 94.445 |  | 94.445 |
| E3 |  | 95.216 |  | 95.216 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 67.772 |  | 67.772 |
| E2 |  | 67.214 |  | 67.214 |
| E3 |  | 69.645 |  | 69.645 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.695 |  | 89.695 |
| E2 |  | 89.525 |  | 89.525 |
| E3 |  | 89.786 |  | 89.786 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.585 |  | 92.585 |
| E2 |  | 92.481 |  | 92.481 |
| E3 |  | 92.471 |  | 92.471 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 85.837 |  | 85.837 |
| E2 |  | 85.580 |  | 85.580 |
| E3 |  | 86.203 |  | 86.203 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.369 |  | 93.369 |
| E2 |  | 93.264 |  | 93.264 |
| E3 |  | 93.311 |  | 93.311 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.402 |  | 86.402 |
| E2 |  | 86.174 |  | 86.174 |
| E3 |  | 86.627 |  | 86.627 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.943 |  | 88.943 |
| E2 |  | 88.892 |  | 88.892 |
| E3 |  | 88.854 |  | 88.854 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.194 |  | 87.194 |
| E2 |  | 87.116 |  | 87.116 |
| E3 |  | 87.293 |  | 87.293 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.342 |  | 89.342 |
| E2 |  | 89.297 |  | 89.297 |
| E3 |  | 89.210 |  | 89.210 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.852 |  | 93.852 |
| E2 |  | 93.785 |  | 93.785 |
| E3 |  | 94.113 |  | 94.113 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 66.257 |  | 66.257 |
| E2 |  | 66.274 |  | 66.274 |
| E3 |  | 64.547 |  | 64.547 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 |  | 3/3 |  |
| E2 |  | 3/3 |  |
| E3 |  | 3/3 |  |

## Frozen positional weights

Bins run from the beginning to the end of each retained step. Rows have unit L2 norm.

| Domain | Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Factuality | E1 | 0.1699 | 0.2338 | 0.2950 | 0.3392 | 0.3668 | 0.3847 | 0.4241 | 0.5020 |
| Factuality | E2 | 0.2595 | 0.3202 | 0.3371 | 0.3775 | 0.3758 | 0.3880 | 0.3611 | 0.3896 |
| Factuality | E3 | 0.0320 | 0.1469 | 0.0656 | 0.3308 | 0.1988 | 0.2559 | 0.1066 | 0.8645 |
