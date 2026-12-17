# Qwen Correct3 SEL CMB shared ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| LRQ |  | 88.716 |  | 88.716 |
| Correct3 |  | 89.164 |  | 89.164 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| LRQ |  | 91.165 |  | 91.165 |
| Correct3 |  | 92.301 |  | 92.301 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| LRQ |  | 86.492 |  | 86.492 |
| Correct3 |  | 86.317 |  | 86.317 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| LRQ |  | 86.897 |  | 86.897 |
| Correct3 |  | 88.620 |  | 88.620 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| LRQ |  | 92.945 |  | 92.945 |
| Correct3 |  | 94.264 |  | 94.264 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| LRQ |  | 62.572 |  | 62.572 |
| Correct3 |  | 65.923 |  | 65.923 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 89.868 |  | 89.868 |
| Correct3 |  | 89.620 |  | 89.620 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 92.773 |  | 92.773 |
| Correct3 |  | 92.754 |  | 92.754 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 87.265 |  | 87.265 |
| Correct3 |  | 86.812 |  | 86.812 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 88.925 |  | 88.925 |
| Correct3 |  | 88.250 |  | 88.250 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 93.449 |  | 93.449 |
| Correct3 |  | 93.605 |  | 93.605 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 68.016 |  | 68.016 |
| Correct3 |  | 63.497 |  | 63.497 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ |  | 3/15 |  |
| Correct3 |  | 21/29 |  |
