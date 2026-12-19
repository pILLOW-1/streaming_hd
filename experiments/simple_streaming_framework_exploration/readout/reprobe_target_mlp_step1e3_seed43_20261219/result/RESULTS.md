# Qwen LRQ SEL CMB isolated ReProbe with MLP projection, target marker and Step LR 1e-3 encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| Isolated LRQ | 92.057 | 89.026 |  | 90.541 |
| Target MLP | 91.814 | 87.868 |  | 89.841 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| Isolated LRQ | 94.222 | 92.188 |  | 93.205 |
| Target MLP | 94.280 | 90.522 |  | 92.401 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| Isolated LRQ | 87.215 | 86.155 |  | 86.685 |
| Target MLP | 86.300 | 85.459 |  | 85.879 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| Isolated LRQ | 86.261 | 87.952 |  | 87.107 |
| Target MLP | 85.920 | 87.159 |  | 86.540 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| Isolated LRQ | 95.044 | 93.868 |  | 94.456 |
| Target MLP | 94.914 | 92.582 |  | 93.748 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| Isolated LRQ | 54.051 | 64.159 |  | 59.105 |
| Target MLP | 52.934 | 65.352 |  | 59.143 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 94.013 | 90.139 |  | 92.076 |
| Target MLP | 93.701 | 89.727 |  | 91.714 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 95.297 | 93.562 |  | 94.429 |
| Target MLP | 95.209 | 92.835 |  | 94.022 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 89.718 | 87.073 |  | 88.395 |
| Target MLP | 88.661 | 86.941 |  | 87.801 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 85.050 | 88.866 |  | 86.958 |
| Target MLP | 86.025 | 88.979 |  | 87.502 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 89.692 | 93.997 |  | 91.845 |
| Target MLP | 90.554 | 93.921 |  | 92.238 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Isolated LRQ | 56.776 | 65.148 |  | 60.962 |
| Target MLP | 58.436 | 66.139 |  | 62.288 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Target MLP | 10/18 | 2/2 |  |
