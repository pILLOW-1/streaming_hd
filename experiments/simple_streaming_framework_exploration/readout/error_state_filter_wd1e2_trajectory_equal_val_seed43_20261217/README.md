# Trajectory-equal validation

Do long trajectories dominate checkpoint selection under ordinary validation?

| Configuration | Training | Joint validation |
|---|---|---|
| Original WD | Current-step heads | Unit position weights |
| TrajectoryEqual | Same architecture and loss | Inverse retained trajectory length per position |

| Parameter | Value |
|---|---|
| Qwen domains | Logic, Fact and Science separately |
| Split / fit seed | 43 / 42 |
| Representation | Exp-3 over original token states, ordered retained original step IDs only |
| Batch | Whole trajectories to at least 256 positions |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Epoch cap / patience | 100 / 10 |
| Objectives | Position Step and Prefix BCE with Step detached in recurrence |

Each domain searches depths 1-64. Pool all VAL positions with inverse-length weights. Select one epoch and depth jointly by mean weighted Step and Prefix AUROC, then mean weighted AP and lower weighted BCE. Labels are targets only. One ordinary position-level TEST per frozen winner. Independent replay waived by user. Historical TEST has been seen. Result VAL fields report ordinary scores. Selection metrics use trajectory weights.

Status 1/3 verified. [Details](result/RESULTS.md)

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
