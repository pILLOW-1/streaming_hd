# Feature-wise pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 88.789 | 88.820 |  | 88.805 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 90.229 | 91.549 |  | 90.889 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 78.421 | 84.880 |  | 81.650 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 92.740 | 92.434 |  | 92.587 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 79.957 | 85.541 |  | 82.749 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 83.970 | 89.750 |  | 86.860 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 82.753 | 86.461 |  | 84.607 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 84.091 | 90.680 |  | 87.385 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 93.131 | 95.047 |  | 94.089 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 50.370 | 68.444 |  | 59.407 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 92.510 | 90.371 |  | 91.441 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 93.449 | 93.574 |  | 93.511 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 84.506 | 86.098 |  | 85.302 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 94.537 | 94.354 |  | 94.446 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.734 | 86.802 |  | 86.268 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.871 | 89.491 |  | 87.681 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 86.308 | 87.600 |  | 86.954 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 85.827 | 89.922 |  | 87.874 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 90.509 | 94.712 |  | 92.610 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| FW | 57.616 | 65.361 |  | 61.488 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| FW | 5/5 | 10/10 |  |
