# Shared ReProbe encoder with AdamW on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 91.867 | 89.200 |  | 90.533 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 92.730 | 92.487 |  | 92.608 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.653 | 84.452 |  | 85.052 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.054 | 93.065 |  | 93.560 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.978 | 85.691 |  | 86.335 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 84.689 | 89.127 |  | 86.908 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 83.928 | 86.314 |  | 85.121 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 84.765 | 89.922 |  | 87.344 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.042 | 93.930 |  | 93.986 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 50.386 | 69.807 |  | 60.097 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 92.907 | 90.207 |  | 91.557 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 93.657 | 93.313 |  | 93.485 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.512 | 86.062 |  | 86.287 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.400 | 94.248 |  | 94.324 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 87.915 | 86.587 |  | 87.251 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.418 | 88.368 |  | 86.893 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.682 | 87.606 |  | 87.144 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.292 | 88.542 |  | 86.917 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 90.385 | 93.205 |  | 91.795 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 55.160 | 66.014 |  | 60.587 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| SharedAdamW | 3/3 | 3/3 |  |
