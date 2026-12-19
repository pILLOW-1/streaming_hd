# Qwen LRQ SEL CMB gradient-isolated ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| Shared LRQ |  | 88.716 |  | 88.716 |
| Isolated LRQ |  | 89.026 |  | 89.026 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| Shared LRQ |  | 91.165 |  | 91.165 |
| Isolated LRQ |  | 92.188 |  | 92.188 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| Shared LRQ |  | 86.492 |  | 86.492 |
| Isolated LRQ |  | 86.155 |  | 86.155 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| Shared LRQ |  | 86.897 |  | 86.897 |
| Isolated LRQ |  | 87.952 |  | 87.952 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| Shared LRQ |  | 92.945 |  | 92.945 |
| Isolated LRQ |  | 93.868 |  | 93.868 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| Shared LRQ |  | 62.572 |  | 62.572 |
| Isolated LRQ |  | 64.159 |  | 64.159 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 89.868 |  | 89.868 |
| Isolated LRQ |  | 90.139 |  | 90.139 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 92.773 |  | 92.773 |
| Isolated LRQ |  | 93.562 |  | 93.562 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 87.265 |  | 87.265 |
| Isolated LRQ |  | 87.073 |  | 87.073 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 88.925 |  | 88.925 |
| Isolated LRQ |  | 88.866 |  | 88.866 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 93.449 |  | 93.449 |
| Isolated LRQ |  | 93.997 |  | 93.997 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ |  | 68.016 |  | 68.016 |
| Isolated LRQ |  | 65.148 |  | 65.148 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Isolated LRQ |  | 3/10 |  |
