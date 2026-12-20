# Dual Exp3 linear heads with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| IntraInter (mean) |  | 89.022 |  | 89.022 |
| DualExp3Linear |  | 89.531 |  | 89.531 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| IntraInter (mean) |  | 92.170 |  | 92.170 |
| DualExp3Linear |  | 92.187 |  | 92.187 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| IntraInter (mean) |  | 86.165 |  | 86.165 |
| DualExp3Linear |  | 87.120 |  | 87.120 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| IntraInter (mean) |  | 88.461 |  | 88.461 |
| DualExp3Linear |  | 89.507 |  | 89.507 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| IntraInter (mean) |  | 94.152 |  | 94.152 |
| DualExp3Linear |  | 95.010 |  | 95.010 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| IntraInter (mean) |  | 65.571 |  | 65.571 |
| DualExp3Linear |  | 67.376 |  | 67.376 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 90.172 |  | 90.172 |
| DualExp3Linear |  | 90.189 |  | 90.189 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 93.612 |  | 93.612 |
| DualExp3Linear |  | 93.501 |  | 93.501 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 87.089 |  | 87.089 |
| DualExp3Linear |  | 87.221 |  | 87.221 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 89.481 |  | 89.481 |
| DualExp3Linear |  | 89.094 |  | 89.094 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 94.300 |  | 94.300 |
| DualExp3Linear |  | 94.197 |  | 94.197 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 67.207 |  | 67.207 |
| DualExp3Linear |  | 65.510 |  | 65.510 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| DualExp3Linear |  | 3/3 |  |
