# Intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| IntraInter | 92.816 | 89.022 | 87.304 | 89.714 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| IntraInter | 95.450 | 92.170 | 92.283 | 93.301 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| IntraInter | 86.925 | 86.165 | 85.913 | 86.335 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| IntraInter | 85.999 | 88.461 | 77.519 | 83.993 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| IntraInter | 94.954 | 94.152 | 96.125 | 95.077 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| IntraInter | 53.156 | 65.571 | 63.734 | 60.820 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 93.880 | 90.172 | 84.466 | 89.506 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 95.544 | 93.612 | 90.782 | 93.313 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 88.317 | 87.089 | 83.102 | 86.169 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 85.456 | 89.481 | 75.371 | 83.436 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 90.214 | 94.300 | 95.220 | 93.245 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 56.478 | 67.207 | 64.880 | 62.855 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| IntraInter | 12/8 | 3/7 | 8/19 |
