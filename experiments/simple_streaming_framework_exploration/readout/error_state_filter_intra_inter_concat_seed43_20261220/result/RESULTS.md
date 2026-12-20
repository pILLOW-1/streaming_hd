# Concatenated event inputs with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| IntraInter (mean) |  | 89.022 |  | 89.022 |
| IntraInterConcat |  | 88.913 |  | 88.913 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| IntraInter (mean) |  | 92.170 |  | 92.170 |
| IntraInterConcat |  | 91.937 |  | 91.937 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| IntraInter (mean) |  | 86.165 |  | 86.165 |
| IntraInterConcat |  | 86.168 |  | 86.168 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| IntraInter (mean) |  | 88.461 |  | 88.461 |
| IntraInterConcat |  | 87.886 |  | 87.886 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| IntraInter (mean) |  | 94.152 |  | 94.152 |
| IntraInterConcat |  | 93.995 |  | 93.995 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| IntraInter (mean) |  | 65.571 |  | 65.571 |
| IntraInterConcat |  | 63.320 |  | 63.320 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 90.172 |  | 90.172 |
| IntraInterConcat |  | 90.017 |  | 90.017 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 93.612 |  | 93.612 |
| IntraInterConcat |  | 93.306 |  | 93.306 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 87.089 |  | 87.089 |
| IntraInterConcat |  | 87.070 |  | 87.070 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 89.481 |  | 89.481 |
| IntraInterConcat |  | 89.424 |  | 89.424 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 94.300 |  | 94.300 |
| IntraInterConcat |  | 94.292 |  | 94.292 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| IntraInter (mean) |  | 67.207 |  | 67.207 |
| IntraInterConcat |  | 66.924 |  | 66.924 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| IntraInterConcat |  | 3/7 |  |
