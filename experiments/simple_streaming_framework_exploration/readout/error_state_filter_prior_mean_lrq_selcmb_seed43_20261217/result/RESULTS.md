# Prior-mean event heads with separate learning rates and epochs

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 |  |  |
| LRQ baseline | 91.433 | 90.273 |  |  |
| PriorMean_LRQ_SEL_CMB | 90.622 | 90.273 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 |  |  |
| LRQ baseline | 93.961 | 93.214 |  |  |
| PriorMean_LRQ_SEL_CMB | 93.451 | 93.214 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 |  |  |
| LRQ baseline | 85.781 | 87.603 |  |  |
| PriorMean_LRQ_SEL_CMB | 84.299 | 87.603 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 |  |  |
| LRQ baseline | 86.132 | 90.534 |  |  |
| PriorMean_LRQ_SEL_CMB | 84.425 | 90.459 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 |  |  |
| LRQ baseline | 94.456 | 95.128 |  |  |
| PriorMean_LRQ_SEL_CMB | 92.788 | 95.195 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 |  |  |
| LRQ baseline | 55.601 | 72.059 |  |  |
| PriorMean_LRQ_SEL_CMB | 53.751 | 71.411 |  |  |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| PriorMean_LRQ_SEL_CMB | 33 / 40 / 46 | 47 / 17 / 11 |  |
