# Separate learning rates and epochs with combined validation

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| LRQ_SEL_CMB | 91.433 | 90.273 | 87.865 | 89.857 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| LRQ_SEL_CMB | 93.961 | 93.214 | 92.741 | 93.305 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| LRQ_SEL_CMB | 85.781 | 87.603 | 86.504 | 86.629 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| LRQ_SEL_CMB | 86.132 | 90.534 | 77.437 | 84.701 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| LRQ_SEL_CMB | 94.456 | 95.128 | 95.149 | 94.911 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| LRQ_SEL_CMB | 55.601 | 72.059 | 64.314 | 63.992 |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ_SEL_CMB | 49 / 49 / 48 | 47 / 17 / 11 | 47 / 25 / 3 |
