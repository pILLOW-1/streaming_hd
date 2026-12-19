# Qwen ReProbe Step and linear prefix-context events encoder

Fixed layers. Joint Step and Prefix epoch selection. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| ReProbe + c_t | 90.672 | 88.053 | 85.916 | 88.214 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| ReProbe + c_t | 93.180 | 91.006 | 90.159 | 91.448 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| ReProbe + c_t | 85.066 | 85.374 | 84.731 | 85.057 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| ReProbe + c_t | 85.280 | 88.834 | 77.158 | 83.757 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| ReProbe + c_t | 94.558 | 93.939 | 95.363 | 94.620 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| ReProbe + c_t | 51.254 | 68.302 | 63.670 | 61.075 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 93.417 | 89.359 | 82.756 | 88.511 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 94.889 | 93.096 | 88.189 | 92.058 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 88.495 | 86.010 | 81.582 | 85.362 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 85.457 | 88.818 | 74.296 | 82.857 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 90.237 | 93.795 | 93.616 | 92.550 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| ReProbe + c_t | 56.343 | 65.813 | 64.084 | 62.080 |

## Selected epochs (Step / Prefix)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbe + c_t | 22/22 | 10/10 | 12/12 |
