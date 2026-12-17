# Qwen shared ReProbe encoder

Fixed layers. Independent epoch selection for each arm. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  | 90.765 |
| Shared | 91.907 | 87.999 |  | 89.953 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 |  | 93.575 |
| Shared | 93.922 | 90.749 |  | 92.336 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 |  | 86.517 |
| Shared | 87.402 | 85.502 |  | 86.452 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  | 88.390 |
| Shared | 85.843 | 86.663 |  | 86.253 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 |  | 95.022 |
| Shared | 94.683 | 92.997 |  | 93.840 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 |  | 63.276 |
| Shared | 53.420 | 61.190 |  | 57.305 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 93.771 | 89.659 |  | 91.715 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 94.953 | 93.087 |  | 94.020 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 89.816 | 86.587 |  | 88.202 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 85.526 | 87.380 |  | 86.453 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 90.194 | 92.950 |  | 91.572 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 57.091 | 61.634 |  | 59.363 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Shared | 26 | 3 |  |
