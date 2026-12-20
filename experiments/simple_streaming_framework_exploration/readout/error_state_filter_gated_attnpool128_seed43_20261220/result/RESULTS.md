# Qwen gated attention pooling encoder

Fixed layers. Joint Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| Gated attention pooling |  | 88.910 |  | 88.910 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| Gated attention pooling |  | 91.768 |  | 91.768 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| Gated attention pooling |  | 86.316 |  | 86.316 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| Gated attention pooling |  | 89.263 |  | 89.263 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| Gated attention pooling |  | 94.230 |  | 94.230 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| Gated attention pooling |  | 69.288 |  | 69.288 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 89.704 |  | 89.704 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 92.717 |  | 92.717 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 87.004 |  | 87.004 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 87.964 |  | 87.964 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 93.049 |  | 93.049 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Gated attention pooling |  | 64.467 |  | 64.467 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Gated attention pooling |  | 5/5 |  |
