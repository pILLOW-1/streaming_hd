# Error-state filter with Step OT residual on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | -0.001 | -0.002 |  | -0.002 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | -0.042 | -0.002 |  | -0.022 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 91.403 | 90.124 |  | 90.764 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 92.402 | 92.656 |  | 92.529 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 84.208 | 86.467 |  | 85.338 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 93.953 | 93.184 |  | 93.569 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 85.701 | 87.346 |  | 86.524 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.149 | 90.586 |  | 88.368 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 84.879 | 88.850 |  | 86.865 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.276 | 91.077 |  | 88.676 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.080 | 95.040 |  | 95.060 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 53.395 | 72.671 |  | 63.033 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 94.425 | 90.109 |  | 92.267 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.107 | 92.773 |  | 93.940 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 88.605 | 86.555 |  | 87.580 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 95.753 | 93.483 |  | 94.618 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 89.986 | 87.087 |  | 88.536 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.668 | 88.919 |  | 87.794 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 88.088 | 87.733 |  | 87.911 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 86.527 | 89.189 |  | 87.858 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 91.171 | 93.698 |  | 92.435 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT | 59.240 | 66.828 |  | 63.034 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| OT | 13/13 | 8/8 |  |
