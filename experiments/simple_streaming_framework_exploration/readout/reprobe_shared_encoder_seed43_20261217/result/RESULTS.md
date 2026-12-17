# Qwen shared ReProbe encoder

Fixed layers. Independent epoch selection for each arm. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| Shared | 91.907 | 87.999 | 86.517 | 88.808 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| Shared | 93.922 | 90.749 | 91.683 | 92.118 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| Shared | 87.402 | 85.502 | 85.075 | 85.993 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| Shared | 85.843 | 86.663 | 77.868 | 83.458 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| Shared | 94.683 | 92.997 | 95.506 | 94.396 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| Shared | 53.420 | 61.190 | 64.800 | 59.804 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 93.771 | 89.659 | 83.664 | 89.031 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 94.953 | 93.087 | 89.974 | 92.671 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 89.816 | 86.587 | 82.301 | 86.235 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 85.526 | 87.380 | 75.063 | 82.656 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 90.194 | 92.950 | 94.690 | 92.611 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Shared | 57.091 | 61.634 | 64.689 | 61.138 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Shared | 26 | 3 | 20 |
