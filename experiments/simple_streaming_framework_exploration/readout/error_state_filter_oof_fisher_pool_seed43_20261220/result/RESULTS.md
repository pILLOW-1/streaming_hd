# Cross-fitted Fisher pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 91.938 | 89.125 |  | 90.531 |
| E2 | 92.118 | 88.774 |  | 90.446 |
| E3 | 91.159 | 89.868 |  | 90.514 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 92.921 | 91.701 |  | 92.311 |
| E2 | 93.089 | 91.440 |  | 92.265 |
| E3 | 92.189 | 92.279 |  | 92.234 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 84.854 | 85.404 |  | 85.129 |
| E2 | 85.124 | 84.922 |  | 85.023 |
| E3 | 83.746 | 86.386 |  | 85.066 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.386 | 92.429 |  | 93.408 |
| E2 | 94.531 | 92.186 |  | 93.358 |
| E3 | 93.706 | 92.870 |  | 93.288 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.464 | 86.126 |  | 86.295 |
| E2 | 86.723 | 85.677 |  | 86.200 |
| E3 | 85.466 | 87.144 |  | 86.305 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.800 | 89.380 |  | 87.590 |
| E2 | 85.989 | 89.022 |  | 87.506 |
| E3 | 86.191 | 90.124 |  | 88.158 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.000 | 86.840 |  | 85.920 |
| E2 | 84.843 | 86.435 |  | 85.639 |
| E3 | 84.394 | 87.981 |  | 86.187 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.880 | 90.098 |  | 87.989 |
| E2 | 86.103 | 89.753 |  | 87.928 |
| E3 | 86.371 | 90.730 |  | 88.550 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.407 | 94.752 |  | 94.580 |
| E2 | 94.489 | 94.445 |  | 94.467 |
| E3 | 95.016 | 95.216 |  | 95.116 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 54.234 | 67.772 |  | 61.003 |
| E2 | 54.815 | 67.214 |  | 61.014 |
| E3 | 53.827 | 69.645 |  | 61.736 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.519 | 89.695 |  | 92.107 |
| E2 | 94.392 | 89.525 |  | 91.958 |
| E3 | 94.612 | 89.786 |  | 92.199 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.198 | 92.585 |  | 93.891 |
| E2 | 95.089 | 92.481 |  | 93.785 |
| E3 | 95.275 | 92.471 |  | 93.873 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 88.731 | 85.837 |  | 87.284 |
| E2 | 88.444 | 85.580 |  | 87.012 |
| E3 | 88.962 | 86.203 |  | 87.582 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.819 | 93.369 |  | 94.594 |
| E2 | 95.722 | 93.264 |  | 94.493 |
| E3 | 95.877 | 93.311 |  | 94.594 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.175 | 86.402 |  | 88.288 |
| E2 | 89.944 | 86.174 |  | 88.059 |
| E3 | 90.384 | 86.627 |  | 88.506 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.358 | 88.943 |  | 87.651 |
| E2 | 86.614 | 88.892 |  | 87.753 |
| E3 | 86.070 | 88.854 |  | 87.462 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 87.593 | 87.194 |  | 87.393 |
| E2 | 86.813 | 87.116 |  | 86.965 |
| E3 | 87.097 | 87.293 |  | 87.195 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 86.236 | 89.342 |  | 87.789 |
| E2 | 86.594 | 89.297 |  | 87.945 |
| E3 | 85.968 | 89.210 |  | 87.589 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.716 | 93.852 |  | 92.284 |
| E2 | 90.945 | 93.785 |  | 92.365 |
| E3 | 90.610 | 94.113 |  | 92.361 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 59.816 | 66.257 |  | 63.036 |
| E2 | 60.233 | 66.274 |  | 63.254 |
| E3 | 58.416 | 64.547 |  | 61.481 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 5/5 | 3/3 |  |
| E2 | 5/5 | 3/3 |  |
| E3 | 5/5 | 3/3 |  |

## Frozen positional weights

Bins run from the beginning to the end of each retained step. Rows have unit L2 norm.

| Domain | Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | E1 | 0.2589 | 0.2573 | 0.2921 | 0.3202 | 0.3329 | 0.3762 | 0.4203 | 0.4999 |
| Logic | E2 | 0.3288 | 0.3603 | 0.3336 | 0.3621 | 0.3311 | 0.3661 | 0.3614 | 0.3815 |
| Logic | E3 | 0.1302 | 0.2293 | 0.2321 | 0.2350 | -0.0547 | 0.1164 | 0.4143 | 0.7957 |
| Factuality | E1 | 0.1699 | 0.2338 | 0.2950 | 0.3392 | 0.3668 | 0.3847 | 0.4241 | 0.5020 |
| Factuality | E2 | 0.2595 | 0.3202 | 0.3371 | 0.3775 | 0.3758 | 0.3880 | 0.3611 | 0.3896 |
| Factuality | E3 | 0.0320 | 0.1469 | 0.0656 | 0.3308 | 0.1988 | 0.2559 | 0.1066 | 0.8645 |
