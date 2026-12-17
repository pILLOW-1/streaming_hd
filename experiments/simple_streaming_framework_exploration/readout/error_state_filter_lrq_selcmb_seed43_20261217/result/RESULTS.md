# Separate learning rates and epochs with combined validation

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.126 |  |  |
| LRQ_SEL_CMB |  | 90.273 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 93.191 |  |  |
| LRQ_SEL_CMB |  | 93.214 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 87.344 |  |  |
| LRQ_SEL_CMB |  | 87.603 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.588 |  |  |
| LRQ_SEL_CMB |  | 90.534 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 95.045 |  |  |
| LRQ_SEL_CMB |  | 95.128 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 72.663 |  |  |
| LRQ_SEL_CMB |  | 72.059 |  |  |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ_SEL_CMB |  | 47 / 17 / 11 |  |
