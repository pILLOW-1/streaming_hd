# Qwen residual token readout

Fixed layers. Independent epoch selection for each arm. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| E1 | 91.603 | 90.124 | 87.377 | 89.701 |
| E2 | 91.407 | 90.126 | 87.374 | 89.636 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| E1 | 93.945 | 93.188 | 91.591 | 92.908 |
| E2 | 93.963 | 93.192 | 91.593 | 92.916 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| E1 | 86.367 | 87.343 | 86.200 | 86.637 |
| E2 | 85.695 | 87.342 | 86.197 | 86.411 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| E1 | 86.229 | 90.582 | 77.482 | 84.764 |
| E2 | 85.931 | 90.587 | 77.515 | 84.678 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| E1 | 95.145 | 95.039 | 94.520 | 94.901 |
| E2 | 94.824 | 95.044 | 94.601 | 94.823 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| E1 | 53.529 | 72.657 | 64.858 | 63.681 |
| E2 | 53.315 | 72.659 | 64.857 | 63.610 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 94.604 | 90.107 | 84.347 | 89.686 |
| E2 | 94.423 | 90.106 | 84.348 | 89.626 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 95.779 | 93.481 | 89.850 | 93.037 |
| E2 | 95.750 | 93.485 | 89.865 | 93.033 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.676 | 87.083 | 83.158 | 86.972 |
| E2 | 89.986 | 87.079 | 83.156 | 86.740 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.970 | 88.914 | 73.980 | 82.955 |
| E2 | 86.096 | 88.912 | 74.016 | 83.008 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 90.566 | 93.699 | 92.313 | 92.193 |
| E2 | 90.586 | 93.697 | 92.446 | 92.243 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 57.975 | 66.796 | 64.290 | 63.021 |
| E2 | 58.752 | 66.794 | 64.274 | 63.273 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 9 | 8 | 3 |
| E2 | 13 | 8 | 3 |
