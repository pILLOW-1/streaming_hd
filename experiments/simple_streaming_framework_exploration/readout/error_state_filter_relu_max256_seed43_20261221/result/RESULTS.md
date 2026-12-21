# Projected ReLU max pooling on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | -2.264 | -1.240 | -0.351 | -1.285 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | -1.136 | -2.593 | +0.135 | -1.198 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 89.141 | 88.886 | 87.030 | 88.352 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 90.611 | 90.396 | 88.340 | 89.783 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 78.552 | 86.705 | 85.663 | 83.640 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 92.940 | 90.726 | 90.928 | 91.531 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 80.648 | 87.216 | 85.941 | 84.602 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 85.056 | 87.995 | 77.670 | 83.574 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 83.428 | 84.893 | 76.905 | 81.742 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 85.218 | 88.873 | 77.725 | 83.939 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 94.355 | 93.922 | 95.623 | 94.633 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 50.952 | 64.157 | 64.368 | 59.826 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 92.116 | 90.133 | 84.530 | 88.926 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 93.150 | 92.430 | 86.317 | 90.633 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 83.302 | 87.066 | 82.655 | 84.341 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 94.315 | 92.904 | 90.359 | 92.526 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 84.767 | 87.649 | 83.270 | 85.229 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 86.806 | 88.937 | 74.658 | 83.467 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 86.840 | 87.310 | 74.063 | 82.738 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 86.802 | 89.308 | 74.711 | 83.607 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 91.363 | 94.007 | 94.860 | 93.410 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Max256 | 59.047 | 65.507 | 63.980 | 62.845 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Max256 | 6/6 | 3/3 | 8/8 |
