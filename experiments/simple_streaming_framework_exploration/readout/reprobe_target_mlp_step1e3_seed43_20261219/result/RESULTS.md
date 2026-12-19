# Qwen LRQ SEL CMB isolated ReProbe with MLP projection, target marker and Step LR 1e-3 encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| Isolated LRQ | 92.057 | 89.026 | 87.292 | 89.458 |
| Target MLP | 91.814 | 87.868 | 86.661 | 88.781 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| Isolated LRQ | 94.222 | 92.188 | 92.137 | 92.849 |
| Target MLP | 94.280 | 90.522 | 92.276 | 92.359 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| Isolated LRQ | 87.215 | 86.155 | 85.939 | 86.436 |
| Target MLP | 86.300 | 85.459 | 85.094 | 85.618 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| Isolated LRQ | 86.261 | 87.952 | 76.393 | 83.536 |
| Target MLP | 85.920 | 87.159 | 74.259 | 82.446 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| Isolated LRQ | 95.044 | 93.868 | 96.929 | 95.280 |
| Target MLP | 94.914 | 92.582 | 96.464 | 94.653 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| Isolated LRQ | 54.051 | 64.159 | 61.179 | 59.796 |
| Target MLP | 52.934 | 65.352 | 57.808 | 58.698 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 94.013 | 90.139 | 84.307 | 89.486 |
| Target MLP | 93.701 | 89.727 | 84.129 | 89.186 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 95.297 | 93.562 | 90.401 | 93.087 |
| Target MLP | 95.209 | 92.835 | 91.909 | 93.318 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 89.718 | 87.073 | 82.990 | 86.594 |
| Target MLP | 88.661 | 86.941 | 82.447 | 86.016 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 85.050 | 88.866 | 71.064 | 81.660 |
| Target MLP | 86.025 | 88.979 | 67.977 | 80.994 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 89.692 | 93.997 | 95.311 | 93.000 |
| Target MLP | 90.554 | 93.921 | 95.831 | 93.435 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 56.776 | 65.148 | 58.248 | 60.057 |
| Target MLP | 58.436 | 66.139 | 53.254 | 59.276 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Target MLP | 10/18 | 2/2 | 4/18 |
