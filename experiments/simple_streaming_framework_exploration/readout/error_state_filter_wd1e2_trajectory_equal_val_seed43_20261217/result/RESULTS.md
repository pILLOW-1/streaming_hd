# Trajectory-equal validation for joint selection

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| TrajectoryEqual | 91.518 | 89.868 | 86.962 | 89.449 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| TrajectoryEqual | 94.097 | 92.834 | 91.187 | 92.706 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| TrajectoryEqual | 85.751 | 87.176 | 85.782 | 86.237 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| TrajectoryEqual | 85.377 | 90.252 | 77.893 | 84.507 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| TrajectoryEqual | 94.564 | 95.197 | 96.568 | 95.443 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| TrajectoryEqual | 51.680 | 70.362 | 64.057 | 62.033 |

## Shared layer / epoch by mean trajectory-equal VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TrajectoryEqual | 36 / 12 | 47 / 5 | 48 / 11 |
