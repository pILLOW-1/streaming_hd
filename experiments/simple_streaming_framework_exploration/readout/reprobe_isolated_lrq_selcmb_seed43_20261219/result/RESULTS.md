# Qwen LRQ SEL CMB gradient-isolated ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| Shared LRQ | 91.391 | 88.716 | 86.173 | 88.760 |
| Isolated LRQ | 92.057 | 89.026 | 87.292 | 89.458 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| Shared LRQ | 94.248 | 91.165 | 92.922 | 92.778 |
| Isolated LRQ | 94.222 | 92.188 | 92.137 | 92.849 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| Shared LRQ | 85.005 | 86.492 | 84.289 | 85.262 |
| Isolated LRQ | 87.215 | 86.155 | 85.939 | 86.436 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| Shared LRQ | 85.405 | 86.897 | 77.706 | 83.336 |
| Isolated LRQ | 86.261 | 87.952 | 76.393 | 83.536 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| Shared LRQ | 94.426 | 92.945 | 96.632 | 94.668 |
| Isolated LRQ | 95.044 | 93.868 | 96.929 | 95.280 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| Shared LRQ | 52.318 | 62.572 | 63.684 | 59.524 |
| Isolated LRQ | 54.051 | 64.159 | 61.179 | 59.796 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 93.994 | 89.868 | 83.469 | 89.110 |
| Isolated LRQ | 94.013 | 90.139 | 84.307 | 89.486 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 95.535 | 92.773 | 91.519 | 93.276 |
| Isolated LRQ | 95.297 | 93.562 | 90.401 | 93.087 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 88.841 | 87.265 | 81.729 | 85.945 |
| Isolated LRQ | 89.718 | 87.073 | 82.990 | 86.594 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 85.577 | 88.925 | 75.764 | 83.422 |
| Isolated LRQ | 85.050 | 88.866 | 71.064 | 81.660 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 90.316 | 93.449 | 95.891 | 93.219 |
| Isolated LRQ | 89.692 | 93.997 | 95.311 | 93.000 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 56.712 | 68.016 | 65.126 | 63.285 |
| Isolated LRQ | 56.776 | 65.148 | 58.248 | 60.057 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Isolated LRQ | 21/31 | 3/10 | 8/17 |
