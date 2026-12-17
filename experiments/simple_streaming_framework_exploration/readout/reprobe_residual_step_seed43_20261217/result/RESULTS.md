# Qwen residual token readout

Fixed layers. Independent epoch selection for each arm. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| E1 | 91.603 | 90.124 |  | 90.864 |
| E2 | 91.407 | 90.126 |  | 90.766 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| E1 | 93.945 | 93.188 |  | 93.566 |
| E2 | 93.963 | 93.192 |  | 93.577 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| E1 | 86.367 | 87.343 |  | 86.855 |
| E2 | 85.695 | 87.342 |  | 86.518 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| E1 | 86.229 | 90.582 |  | 88.406 |
| E2 | 85.931 | 90.587 |  | 88.259 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| E1 | 95.145 | 95.039 |  | 95.092 |
| E2 | 94.824 | 95.044 |  | 94.934 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| E1 | 53.529 | 72.657 |  | 63.093 |
| E2 | 53.315 | 72.659 |  | 62.987 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.604 | 90.107 |  | 92.355 |
| E2 | 94.423 | 90.106 |  | 92.264 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.779 | 93.481 |  | 94.630 |
| E2 | 95.750 | 93.485 |  | 94.617 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.676 | 87.083 |  | 88.880 |
| E2 | 89.986 | 87.079 |  | 88.532 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.970 | 88.914 |  | 87.442 |
| E2 | 86.096 | 88.912 |  | 87.504 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.566 | 93.699 |  | 92.133 |
| E2 | 90.586 | 93.697 |  | 92.142 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 57.975 | 66.796 |  | 62.386 |
| E2 | 58.752 | 66.794 |  | 62.773 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 9 | 8 |  |
| E2 | 13 | 8 |  |
