# Qwen LRQ SEL CMB gradient-isolated ReProbe encoder

Fixed layers. Independent Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| Shared LRQ | 91.391 | 88.716 |  | 90.053 |
| Isolated LRQ | 92.057 | 89.026 |  | 90.541 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| Shared LRQ | 94.248 | 91.165 |  | 92.707 |
| Isolated LRQ | 94.222 | 92.188 |  | 93.205 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| Shared LRQ | 85.005 | 86.492 |  | 85.748 |
| Isolated LRQ | 87.215 | 86.155 |  | 86.685 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| Shared LRQ | 85.405 | 86.897 |  | 86.151 |
| Isolated LRQ | 86.261 | 87.952 |  | 87.107 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| Shared LRQ | 94.426 | 92.945 |  | 93.686 |
| Isolated LRQ | 95.044 | 93.868 |  | 94.456 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| Shared LRQ | 52.318 | 62.572 |  | 57.445 |
| Isolated LRQ | 54.051 | 64.159 |  | 59.105 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 93.994 | 89.868 |  | 91.931 |
| Isolated LRQ | 94.013 | 90.139 |  | 92.076 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 95.535 | 92.773 |  | 94.154 |
| Isolated LRQ | 95.297 | 93.562 |  | 94.429 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 88.841 | 87.265 |  | 88.053 |
| Isolated LRQ | 89.718 | 87.073 |  | 88.395 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 85.577 | 88.925 |  | 87.251 |
| Isolated LRQ | 85.050 | 88.866 |  | 86.958 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 90.316 | 93.449 |  | 91.883 |
| Isolated LRQ | 89.692 | 93.997 |  | 91.845 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared LRQ | 56.712 | 68.016 |  | 62.364 |
| Isolated LRQ | 56.776 | 65.148 |  | 60.962 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Isolated LRQ | 21/31 | 3/10 |  |
