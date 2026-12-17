# Frozen Step and history-conditioned events

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| E2 | 91.404 | 90.126 | 87.380 | 89.637 |
| E3 | 91.404 | 90.126 | 87.380 | 89.637 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| E2 | 93.960 | 93.191 | 91.604 | 92.918 |
| E3 | 93.960 | 93.191 | 91.604 | 92.918 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| E2 | 85.690 | 87.344 | 86.201 | 86.412 |
| E3 | 85.690 | 87.344 | 86.201 | 86.412 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| E2 | 86.362 | 90.496 | 73.454 | 83.437 |
| E3 | 84.529 | 90.391 | 78.087 | 84.336 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| E2 | 95.518 | 95.275 | 94.441 | 95.078 |
| E3 | 93.869 | 95.029 | 95.426 | 94.775 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| E2 | 52.783 | 71.273 | 57.904 | 60.653 |
| E3 | 50.273 | 71.741 | 65.241 | 62.418 |

## Selected epochs by Prefix VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E2 | 5 | 9 | 6 |
| E3 | 5 | 13 | 2 |
