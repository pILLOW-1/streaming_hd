# Dual Exp3 linear heads with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| IntraInter (mean) | 92.816 | 89.022 |  | 90.919 |
| DualExp3Linear | 90.661 | 89.531 |  | 90.096 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| IntraInter (mean) | 95.450 | 92.170 |  | 93.810 |
| DualExp3Linear | 92.704 | 92.187 |  | 92.445 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| IntraInter (mean) | 86.925 | 86.165 |  | 86.545 |
| DualExp3Linear | 86.094 | 87.120 |  | 86.607 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| IntraInter (mean) | 85.999 | 88.461 |  | 87.230 |
| DualExp3Linear | 85.216 | 89.507 |  | 87.361 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| IntraInter (mean) | 94.954 | 94.152 |  | 94.553 |
| DualExp3Linear | 94.286 | 95.010 |  | 94.648 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| IntraInter (mean) | 53.156 | 65.571 |  | 59.363 |
| DualExp3Linear | 51.951 | 67.376 |  | 59.663 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 93.880 | 90.172 |  | 92.026 |
| DualExp3Linear | 93.432 | 90.189 |  | 91.810 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 95.544 | 93.612 |  | 94.578 |
| DualExp3Linear | 94.631 | 93.501 |  | 94.066 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 88.317 | 87.089 |  | 87.703 |
| DualExp3Linear | 89.423 | 87.221 |  | 88.322 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 85.456 | 89.481 |  | 87.468 |
| DualExp3Linear | 85.464 | 89.094 |  | 87.279 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 90.214 | 94.300 |  | 92.257 |
| DualExp3Linear | 89.991 | 94.197 |  | 92.094 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) | 56.478 | 67.207 |  | 61.842 |
| DualExp3Linear | 57.888 | 65.510 |  | 61.699 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| DualExp3Linear | 3/6 | 3/3 |  |
