# Qwen LRQ SEL CMB shared ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| LRQ |  | 88.716 |  | 88.716 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| LRQ |  | 91.165 |  | 91.165 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| LRQ |  | 86.492 |  | 86.492 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| LRQ |  | 86.897 |  | 86.897 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| LRQ |  | 92.945 |  | 92.945 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| LRQ |  | 62.572 |  | 62.572 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 89.868 |  | 89.868 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 92.773 |  | 92.773 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 87.265 |  | 87.265 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 88.925 |  | 88.925 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 93.449 |  | 93.449 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LRQ |  | 68.016 |  | 68.016 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ |  | 3/15 |  |
