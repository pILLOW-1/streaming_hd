# Shared ReProbe encoder with AdamW on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | +0.463 | -0.926 | -1.280 | -0.581 |

### TEST Prefix AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | -1.502 | -1.461 | +0.508 | -0.819 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 91.867 | 89.200 | 86.101 | 89.056 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 92.730 | 92.487 | 89.296 | 91.504 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.653 | 84.452 | 82.769 | 84.291 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.054 | 93.065 | 93.355 | 93.491 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.978 | 85.691 | 84.075 | 85.582 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 84.689 | 89.127 | 78.042 | 83.953 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 83.928 | 86.314 | 79.435 | 83.226 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 84.765 | 89.922 | 77.941 | 84.209 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.042 | 93.930 | 95.207 | 94.393 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 50.386 | 69.807 | 65.326 | 61.840 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 92.907 | 90.207 | 83.555 | 88.890 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 93.657 | 93.313 | 86.443 | 91.138 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.512 | 86.062 | 80.525 | 84.366 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 94.400 | 94.248 | 92.990 | 93.879 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 87.915 | 86.587 | 81.516 | 85.339 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.418 | 88.368 | 76.261 | 83.349 |

### Prefix A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 86.682 | 87.606 | 77.813 | 84.034 |

### Prefix B vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 85.292 | 88.542 | 76.125 | 83.320 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 90.385 | 93.205 | 93.836 | 92.475 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SharedAdamW | 55.160 | 66.014 | 66.972 | 62.715 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| SharedAdamW | 3/3 | 3/3 | 5/5 |
