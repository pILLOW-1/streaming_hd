# Trajectory-equal validation for joint selection

All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.126 |  |  |
| TrajectoryEqual |  | 89.868 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 93.191 |  |  |
| TrajectoryEqual |  | 92.834 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 87.344 |  |  |
| TrajectoryEqual |  | 87.176 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.588 |  |  |
| TrajectoryEqual |  | 90.252 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 95.045 |  |  |
| TrajectoryEqual |  | 95.197 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 72.663 |  |  |
| TrajectoryEqual |  | 70.362 |  |  |

## Shared layer / epoch by mean trajectory-equal VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TrajectoryEqual |  | 47 / 5 |  |
