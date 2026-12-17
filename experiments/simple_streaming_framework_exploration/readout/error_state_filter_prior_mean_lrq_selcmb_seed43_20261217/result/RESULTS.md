# Prior-mean event heads with separate learning rates and epochs

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| LRQ baseline | 91.433 | 90.273 | 87.865 | 89.857 |
| PriorMean_LRQ_SEL_CMB | 90.622 | 90.273 | 86.846 | 89.247 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| LRQ baseline | 93.961 | 93.214 | 92.741 | 93.305 |
| PriorMean_LRQ_SEL_CMB | 93.451 | 93.214 | 91.946 | 92.870 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| LRQ baseline | 85.781 | 87.603 | 86.504 | 86.629 |
| PriorMean_LRQ_SEL_CMB | 84.299 | 87.603 | 85.422 | 85.775 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| LRQ baseline | 86.132 | 90.534 | 77.437 | 84.701 |
| PriorMean_LRQ_SEL_CMB | 84.425 | 90.459 | 78.914 | 84.599 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| LRQ baseline | 94.456 | 95.128 | 95.149 | 94.911 |
| PriorMean_LRQ_SEL_CMB | 92.788 | 95.195 | 95.395 | 94.459 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| LRQ baseline | 55.601 | 72.059 | 64.314 | 63.992 |
| PriorMean_LRQ_SEL_CMB | 53.751 | 71.411 | 66.704 | 63.955 |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| PriorMean_LRQ_SEL_CMB | 33 / 40 / 46 | 47 / 17 / 11 | 43 / 25 / 14 |
