# Shared ReProbe encoder with AdamW on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 89.200 |  | 89.200 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 92.487 |  | 92.487 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 84.452 |  | 84.452 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 93.065 |  | 93.065 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 85.691 |  | 85.691 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 89.127 |  | 89.127 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 86.314 |  | 86.314 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 89.922 |  | 89.922 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 93.930 |  | 93.930 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 69.807 |  | 69.807 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 90.207 |  | 90.207 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 93.313 |  | 93.313 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 86.062 |  | 86.062 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 94.248 |  | 94.248 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 86.587 |  | 86.587 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 88.368 |  | 88.368 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 87.606 |  | 87.606 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 88.542 |  | 88.542 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 93.205 |  | 93.205 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW |  | 66.014 |  | 66.014 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| SharedAdamW |  | 3/3 |  |
