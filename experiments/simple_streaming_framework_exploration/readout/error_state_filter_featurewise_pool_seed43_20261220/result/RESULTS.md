# Feature-wise pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 88.789 | 88.820 | 87.113 | 88.241 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 90.229 | 91.549 | 88.371 | 90.049 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 78.421 | 84.880 | 85.801 | 83.034 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 92.740 | 92.434 | 90.799 | 91.991 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 79.957 | 85.541 | 86.084 | 83.860 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 83.970 | 89.750 | 77.771 | 83.830 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 82.753 | 86.461 | 76.804 | 82.006 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 84.091 | 90.680 | 77.841 | 84.204 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 93.131 | 95.047 | 96.099 | 94.759 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 50.370 | 68.444 | 64.192 | 61.002 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 92.510 | 90.371 | 84.682 | 89.188 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 93.449 | 93.574 | 86.355 | 91.126 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 84.506 | 86.098 | 82.928 | 84.511 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 94.537 | 94.354 | 90.236 | 93.042 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.734 | 86.802 | 83.482 | 85.340 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.871 | 89.491 | 74.208 | 83.190 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 86.308 | 87.600 | 73.775 | 82.561 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.827 | 89.922 | 74.246 | 83.332 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 90.509 | 94.712 | 95.350 | 93.524 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 57.616 | 65.361 | 63.032 | 62.003 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| FW | 5/5 | 10/10 | 8/8 |
