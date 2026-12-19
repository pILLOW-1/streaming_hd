# Qwen Self-attention with mean pooling encoder

Fixed layers. Joint Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| Self-attention + mean |  | 83.956 |  | 83.956 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| Self-attention + mean |  | 87.745 |  | 87.745 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| Self-attention + mean |  | 80.518 |  | 80.518 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| Self-attention + mean |  | 87.358 |  | 87.358 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| Self-attention + mean |  | 93.076 |  | 93.076 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| Self-attention + mean |  | 64.358 |  | 64.358 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 85.984 |  | 85.984 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 89.478 |  | 89.478 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 82.854 |  | 82.854 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 88.014 |  | 88.014 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 92.790 |  | 92.790 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Self-attention + mean |  | 65.939 |  | 65.939 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| Self-attention + mean |  | 2/2 |  |
