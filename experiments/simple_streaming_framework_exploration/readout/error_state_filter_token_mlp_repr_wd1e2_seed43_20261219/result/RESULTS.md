# Qwen Token MLP with fixed exponential pooling encoder

Fixed layers. Joint Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| Token MLP | 90.610 | 88.034 |  | 89.322 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| Token MLP | 93.605 | 91.357 |  | 92.481 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| Token MLP | 83.913 | 85.018 |  | 84.466 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| Token MLP | 84.899 | 89.633 |  | 87.266 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| Token MLP | 94.146 | 95.452 |  | 94.799 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| Token MLP | 50.989 | 66.229 |  | 58.609 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 93.766 | 88.681 |  | 91.224 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 95.400 | 92.272 |  | 93.836 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 88.306 | 85.464 |  | 86.885 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 85.952 | 88.175 |  | 87.064 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 90.670 | 93.524 |  | 92.097 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Token MLP | 57.214 | 63.453 |  | 60.333 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Token MLP | 13/13 | 10/10 |  |
