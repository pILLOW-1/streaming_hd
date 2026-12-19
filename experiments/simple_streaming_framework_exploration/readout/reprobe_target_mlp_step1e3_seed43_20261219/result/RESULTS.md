# Qwen LRQ SEL CMB isolated ReProbe with MLP projection, target marker and Step LR 1e-3 encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| Isolated LRQ |  | 89.026 |  | 89.026 |
| Target MLP |  | 87.868 |  | 87.868 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| Isolated LRQ |  | 92.188 |  | 92.188 |
| Target MLP |  | 90.522 |  | 90.522 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| Isolated LRQ |  | 86.155 |  | 86.155 |
| Target MLP |  | 85.459 |  | 85.459 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| Isolated LRQ |  | 87.952 |  | 87.952 |
| Target MLP |  | 87.159 |  | 87.159 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| Isolated LRQ |  | 93.868 |  | 93.868 |
| Target MLP |  | 92.582 |  | 92.582 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| Isolated LRQ |  | 64.159 |  | 64.159 |
| Target MLP |  | 65.352 |  | 65.352 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 90.139 |  | 90.139 |
| Target MLP |  | 89.727 |  | 89.727 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 93.562 |  | 93.562 |
| Target MLP |  | 92.835 |  | 92.835 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 87.073 |  | 87.073 |
| Target MLP |  | 86.941 |  | 86.941 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 88.866 |  | 88.866 |
| Target MLP |  | 88.979 |  | 88.979 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 93.997 |  | 93.997 |
| Target MLP |  | 93.921 |  | 93.921 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ |  | 65.148 |  | 65.148 |
| Target MLP |  | 66.139 |  | 66.139 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Target MLP |  | 2/2 |  |
