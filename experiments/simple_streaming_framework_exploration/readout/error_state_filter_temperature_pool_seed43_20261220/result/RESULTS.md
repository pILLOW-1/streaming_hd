# Temperature pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.115 |  | 89.115 |
| E2 |  | 89.698 |  | 89.698 |
| E3 |  | 89.469 |  | 89.469 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 91.976 |  | 91.976 |
| E2 |  | 91.813 |  | 91.813 |
| E3 |  | 92.051 |  | 92.051 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 84.983 |  | 84.983 |
| E2 |  | 86.644 |  | 86.644 |
| E3 |  | 85.739 |  | 85.739 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.573 |  | 92.573 |
| E2 |  | 92.157 |  | 92.157 |
| E3 |  | 92.702 |  | 92.702 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 85.977 |  | 85.977 |
| E2 |  | 87.466 |  | 87.466 |
| E3 |  | 86.534 |  | 86.534 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 89.706 |  | 89.706 |
| E2 |  | 88.870 |  | 88.870 |
| E3 |  | 89.278 |  | 89.278 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.010 |  | 87.010 |
| E2 |  | 86.794 |  | 86.794 |
| E3 |  | 87.165 |  | 87.165 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.468 |  | 90.468 |
| E2 |  | 89.457 |  | 89.457 |
| E3 |  | 89.875 |  | 89.875 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 94.745 |  | 94.745 |
| E2 |  | 94.170 |  | 94.170 |
| E3 |  | 94.557 |  | 94.557 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 69.440 |  | 69.440 |
| E2 |  | 67.554 |  | 67.554 |
| E3 |  | 68.047 |  | 68.047 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.021 |  | 90.021 |
| E2 |  | 90.190 |  | 90.190 |
| E3 |  | 89.904 |  | 89.904 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 92.830 |  | 92.830 |
| E2 |  | 92.434 |  | 92.434 |
| E3 |  | 92.501 |  | 92.501 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.271 |  | 86.271 |
| E2 |  | 87.194 |  | 87.194 |
| E3 |  | 86.438 |  | 86.438 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.575 |  | 93.575 |
| E2 |  | 92.966 |  | 92.966 |
| E3 |  | 93.290 |  | 93.290 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 86.836 |  | 86.836 |
| E2 |  | 87.702 |  | 87.702 |
| E3 |  | 86.870 |  | 86.870 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.714 |  | 88.714 |
| E2 |  | 89.670 |  | 89.670 |
| E3 |  | 89.169 |  | 89.169 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.537 |  | 87.537 |
| E2 |  | 88.127 |  | 88.127 |
| E3 |  | 87.900 |  | 87.900 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.982 |  | 88.982 |
| E2 |  | 90.022 |  | 90.022 |
| E3 |  | 89.458 |  | 89.458 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.798 |  | 93.798 |
| E2 |  | 94.525 |  | 94.525 |
| E3 |  | 94.264 |  | 94.264 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 65.215 |  | 65.215 |
| E2 |  | 67.227 |  | 67.227 |
| E3 |  | 65.618 |  | 65.618 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 |  | 5/5 |  |
| E2 |  | 4/4 |  |
| E3 |  | 3/3 |  |
