# Step Exp3 with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 90.126 | 90.126 |
| IntraInter (mean) |  | 89.022 | 89.022 |
| IntraInterExp3 |  | 89.545 | 89.545 |

### Step A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 93.191 | 93.191 |
| IntraInter (mean) |  | 92.170 | 92.170 |
| IntraInterExp3 |  | 92.377 | 92.377 |

### Step A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 87.344 | 87.344 |
| IntraInter (mean) |  | 86.165 | 86.165 |
| IntraInterExp3 |  | 86.975 | 86.975 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 90.588 | 90.588 |
| IntraInter (mean) |  | 88.461 | 88.461 |
| IntraInterExp3 |  | 89.550 | 89.550 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 95.045 | 95.045 |
| IntraInter (mean) |  | 94.152 | 94.152 |
| IntraInterExp3 |  | 94.801 | 94.801 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 |  | 72.663 | 72.663 |
| IntraInter (mean) |  | 65.571 | 65.571 |
| IntraInterExp3 |  | 68.434 | 68.434 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 90.172 | 90.172 |
| IntraInterExp3 |  | 90.161 | 90.161 |

### Step A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 93.612 | 93.612 |
| IntraInterExp3 |  | 93.149 | 93.149 |

### Step A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 87.089 | 87.089 |
| IntraInterExp3 |  | 87.484 | 87.484 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 89.481 | 89.481 |
| IntraInterExp3 |  | 88.792 | 88.792 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 94.300 | 94.300 |
| IntraInterExp3 |  | 93.725 | 93.725 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) |  | 67.207 | 67.207 |
| IntraInterExp3 |  | 65.993 | 65.993 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact |
|---|---:|---:|
| IntraInterExp3 |  | 3/3 |
