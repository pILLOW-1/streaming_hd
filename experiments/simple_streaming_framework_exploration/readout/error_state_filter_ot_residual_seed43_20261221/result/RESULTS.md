# Error-state filter with Step OT residual on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | -0.001 | -0.002 | -0.290 | -0.098 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | -0.042 | -0.002 | +0.010 | -0.011 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 91.403 | 90.124 | 87.090 | 89.539 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 92.402 | 92.656 | 88.993 | 91.350 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 84.208 | 86.467 | 85.106 | 85.260 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 93.953 | 93.184 | 91.922 | 93.020 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 85.701 | 87.346 | 85.741 | 86.263 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.149 | 90.586 | 77.545 | 84.760 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 84.879 | 88.850 | 76.125 | 83.285 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.276 | 91.077 | 77.648 | 85.000 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.080 | 95.040 | 96.363 | 95.495 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 53.395 | 72.671 | 63.603 | 63.223 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 94.425 | 90.109 | 84.023 | 89.519 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.107 | 92.773 | 86.527 | 91.469 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 88.605 | 86.555 | 81.397 | 85.519 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.753 | 93.483 | 90.460 | 93.232 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 89.986 | 87.087 | 82.632 | 86.568 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.668 | 88.919 | 74.379 | 83.322 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 88.088 | 87.733 | 73.656 | 83.159 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.527 | 89.189 | 74.442 | 83.386 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 91.171 | 93.698 | 95.232 | 93.367 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 59.240 | 66.828 | 63.356 | 63.141 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| OT | 13/13 | 8/8 | 14/14 |
