# Step Exp3 with intra-step and inter-step attention

Only verified domains contribute to means.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 90.765 |
| IntraInter (mean) | 92.816 | 89.022 | 90.919 |
| IntraInterExp3 | 90.783 | 89.545 | 90.164 |

### Step A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 93.575 |
| IntraInter (mean) | 95.450 | 92.170 | 93.810 |
| IntraInterExp3 | 93.205 | 92.377 | 92.791 |

### Step A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.517 |
| IntraInter (mean) | 86.925 | 86.165 | 86.545 |
| IntraInterExp3 | 85.368 | 86.975 | 86.172 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 88.390 |
| IntraInter (mean) | 85.999 | 88.461 | 87.230 |
| IntraInterExp3 | 85.813 | 89.550 | 87.682 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 95.022 |
| IntraInter (mean) | 94.954 | 94.152 | 94.553 |
| IntraInterExp3 | 94.768 | 94.801 | 94.784 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 63.276 |
| IntraInter (mean) | 53.156 | 65.571 | 59.363 |
| IntraInterExp3 | 52.971 | 68.434 | 60.702 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 93.880 | 90.172 | 92.026 |
| IntraInterExp3 | 94.358 | 90.161 | 92.260 |

### Step A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 95.544 | 93.612 | 94.578 |
| IntraInterExp3 | 95.670 | 93.149 | 94.409 |

### Step A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 88.317 | 87.089 | 87.703 |
| IntraInterExp3 | 89.973 | 87.484 | 88.728 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 85.456 | 89.481 | 87.468 |
| IntraInterExp3 | 84.492 | 88.792 | 86.642 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 90.214 | 94.300 | 92.257 |
| IntraInterExp3 | 89.337 | 93.725 | 91.531 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Mean |
|---|---:|---:|---:|
| IntraInter (mean) | 56.478 | 67.207 | 61.842 |
| IntraInterExp3 | 54.982 | 65.993 | 60.487 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact |
|---|---:|---:|
| IntraInterExp3 | 28/32 | 3/3 |
