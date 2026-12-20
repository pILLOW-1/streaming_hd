# Dual Exp3 linear heads with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| IntraInter (mean) | 92.816 | 89.022 | 87.304 | 89.714 |
| DualExp3Linear | 90.661 | 89.531 | 87.781 | 89.324 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| IntraInter (mean) | 95.450 | 92.170 | 92.283 | 93.301 |
| DualExp3Linear | 92.704 | 92.187 | 92.404 | 92.432 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| IntraInter (mean) | 86.925 | 86.165 | 85.913 | 86.335 |
| DualExp3Linear | 86.094 | 87.120 | 86.489 | 86.568 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| IntraInter (mean) | 85.999 | 88.461 | 77.519 | 83.993 |
| DualExp3Linear | 85.216 | 89.507 | 77.387 | 84.037 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| IntraInter (mean) | 94.954 | 94.152 | 96.125 | 95.077 |
| DualExp3Linear | 94.286 | 95.010 | 95.983 | 95.093 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| IntraInter (mean) | 53.156 | 65.571 | 63.734 | 60.820 |
| DualExp3Linear | 51.951 | 67.376 | 63.610 | 60.979 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 93.880 | 90.172 | 84.466 | 89.506 |
| DualExp3Linear | 93.432 | 90.189 | 84.558 | 89.393 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 95.544 | 93.612 | 90.782 | 93.313 |
| DualExp3Linear | 94.631 | 93.501 | 89.991 | 92.708 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 88.317 | 87.089 | 83.102 | 86.169 |
| DualExp3Linear | 89.423 | 87.221 | 83.384 | 86.676 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 85.456 | 89.481 | 75.371 | 83.436 |
| DualExp3Linear | 85.464 | 89.094 | 75.614 | 83.391 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 90.214 | 94.300 | 95.220 | 93.245 |
| DualExp3Linear | 89.991 | 94.197 | 94.684 | 92.957 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 56.478 | 67.207 | 64.880 | 62.855 |
| DualExp3Linear | 57.888 | 65.510 | 65.535 | 62.977 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| DualExp3Linear | 3/6 | 3/3 | 18/8 |
