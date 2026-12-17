# Qwen Correct3 SEL CMB shared ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| LRQ | 91.391 | 88.716 |  | 90.053 |
| Correct3 | 91.578 | 89.164 |  | 90.371 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| LRQ | 94.248 | 91.165 |  | 92.707 |
| Correct3 | 93.639 | 92.301 |  | 92.970 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| LRQ | 85.005 | 86.492 |  | 85.748 |
| Correct3 | 86.970 | 86.317 |  | 86.644 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| LRQ | 85.405 | 86.897 |  | 86.151 |
| Correct3 | 85.111 | 88.620 |  | 86.866 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| LRQ | 94.426 | 92.945 |  | 93.686 |
| Correct3 | 94.053 | 94.264 |  | 94.158 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| LRQ | 52.318 | 62.572 |  | 57.445 |
| Correct3 | 52.317 | 65.923 |  | 59.120 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 93.994 | 89.868 |  | 91.931 |
| Correct3 | 93.410 | 89.620 |  | 91.515 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 95.535 | 92.773 |  | 94.154 |
| Correct3 | 94.702 | 92.754 |  | 93.728 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 88.841 | 87.265 |  | 88.053 |
| Correct3 | 89.094 | 86.812 |  | 87.953 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 85.577 | 88.925 |  | 87.251 |
| Correct3 | 84.999 | 88.250 |  | 86.625 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 90.316 | 93.449 |  | 91.883 |
| Correct3 | 89.628 | 93.605 |  | 91.617 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ | 56.712 | 68.016 |  | 62.364 |
| Correct3 | 56.807 | 63.497 |  | 60.152 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ | 15/8 | 3/15 |  |
| Correct3 | 70/45 | 21/29 |  |
