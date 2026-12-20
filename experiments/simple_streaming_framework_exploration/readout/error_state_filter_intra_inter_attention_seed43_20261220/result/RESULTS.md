# Intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| IntraInter | 92.816 | 89.022 |  | 90.919 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| IntraInter | 95.450 | 92.170 |  | 93.810 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| IntraInter | 86.925 | 86.165 |  | 86.545 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| IntraInter | 85.999 | 88.461 |  | 87.230 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| IntraInter | 94.954 | 94.152 |  | 94.553 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| IntraInter | 53.156 | 65.571 |  | 59.363 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 93.880 | 90.172 |  | 92.026 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 95.544 | 93.612 |  | 94.578 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 88.317 | 87.089 |  | 87.703 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 85.456 | 89.481 |  | 87.468 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 90.214 | 94.300 |  | 92.257 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter | 56.478 | 67.207 |  | 61.842 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| IntraInter | 12/8 | 3/7 |  |
