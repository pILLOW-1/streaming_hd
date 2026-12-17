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
| E2 | 86.235 | 90.355 | 77.273 | 84.621 |
| E3 | 84.287 | 89.855 | 78.041 | 84.061 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| E2 | 95.156 | 95.364 | 96.778 | 95.766 |
| E3 | 92.428 | 94.358 | 93.519 | 93.435 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| E2 | 53.519 | 70.210 | 62.821 | 62.183 |
| E3 | 54.433 | 71.745 | 66.573 | 64.250 |

## Selected event layer / epoch by Prefix VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E2 | 34 / 5 | 51 / 9 | 6 / 1 |
| E3 | 28 / 17 | 20 / 12 | 34 / 16 |
