# Qwen LRQ SEL CMB shared ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| LRQ | 91.391 | 88.716 | 86.173 | 88.760 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| LRQ | 94.248 | 91.165 | 92.922 | 92.778 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| LRQ | 85.005 | 86.492 | 84.289 | 85.262 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| LRQ | 85.405 | 86.897 | 77.706 | 83.336 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| LRQ | 94.426 | 92.945 | 96.632 | 94.668 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| LRQ | 52.318 | 62.572 | 63.684 | 59.524 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 93.994 | 89.868 | 83.469 | 89.110 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 95.535 | 92.773 | 91.519 | 93.276 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 88.841 | 87.265 | 81.729 | 85.945 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 85.577 | 88.925 | 75.764 | 83.422 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 90.316 | 93.449 | 95.891 | 93.219 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 56.712 | 68.016 | 65.126 | 63.285 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ | 15/8 | 3/15 | 11/16 |
