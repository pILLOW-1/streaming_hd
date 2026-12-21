# Error-state filter with Step OT residual on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | -0.002 |  | -0.002 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | -0.002 |  | -0.002 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 90.124 |  | 90.124 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 92.656 |  | 92.656 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 86.467 |  | 86.467 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 93.184 |  | 93.184 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 87.346 |  | 87.346 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 90.586 |  | 90.586 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 88.850 |  | 88.850 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 91.077 |  | 91.077 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 95.040 |  | 95.040 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 72.671 |  | 72.671 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 90.109 |  | 90.109 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 92.773 |  | 92.773 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 86.555 |  | 86.555 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 93.483 |  | 93.483 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 87.087 |  | 87.087 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 88.919 |  | 88.919 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 87.733 |  | 87.733 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 89.189 |  | 89.189 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 93.698 |  | 93.698 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| OT |  | 66.828 |  | 66.828 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| OT |  | 8/8 |  |
