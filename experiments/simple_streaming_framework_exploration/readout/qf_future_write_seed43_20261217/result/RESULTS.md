# Qwen fixed-layer validation

Seed43 split. Each arm uses its own jointly selected epoch at the same layer. The control uses saved predictions. One TEST evaluation per frozen checkpoint. Independent replay waived.

## TEST

## Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| FutureWrite | 91.237 | 90.126 | 87.380 | 89.581 |

## Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 93.960 | 93.191 | 91.604 | 92.918 |
| FutureWrite | 93.812 | 93.191 | 91.604 | 92.869 |

## Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 85.690 | 87.344 | 86.201 | 86.412 |
| FutureWrite | 85.482 | 87.344 | 86.201 | 86.342 |

## Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| FutureWrite | 83.675 | 90.559 | 78.634 | 84.289 |

## Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.999 | 95.045 | 94.652 | 94.899 |
| FutureWrite | 91.969 | 95.126 | 95.795 | 94.296 |

## Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 53.890 | 72.663 | 64.852 | 63.802 |
| FutureWrite | 53.255 | 72.193 | 65.919 | 63.789 |

## VAL

## Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 94.423 | 90.108 | 84.354 | 89.628 |
| FutureWrite | 94.206 | 90.108 | 84.354 | 89.556 |

## Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 95.749 | 93.483 | 89.889 | 93.040 |
| FutureWrite | 95.515 | 93.483 | 89.889 | 92.962 |

## Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 89.988 | 87.083 | 83.158 | 86.743 |
| FutureWrite | 89.831 | 87.083 | 83.158 | 86.691 |

## Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.702 | 88.909 | 74.049 | 83.220 |
| FutureWrite | 84.380 | 88.062 | 74.311 | 82.251 |

## Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.166 | 93.695 | 92.533 | 92.465 |
| FutureWrite | 88.754 | 93.296 | 93.779 | 91.943 |

## Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 59.513 | 66.791 | 64.279 | 63.528 |
| FutureWrite | 57.736 | 63.872 | 64.021 | 61.876 |
