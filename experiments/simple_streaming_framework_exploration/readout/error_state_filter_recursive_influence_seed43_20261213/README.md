# Influence of long trajectories on recursive prediction errors

Can a few long samples explain the variation in Prefix AUROC? Use saved held-out TRAIN scores in three disjoint-by-family splits per fit. Families can overlap across repetitions. No inference, official VAL or TEST. Each detector sees only ordered retained steps from frozen text, with labels used as targets only.

| Configuration | Weight assigned to each step |
|---|---|
| Original | One |
| Balanced | Inverse retained trajectory length |
| Trimmed | Zero for the longest 5% of trajectories, one otherwise |

| Training parameter | Value |
|---|---|
| Source | Recursive split heads, WD 0.01, split 43 and training seed 42 |
| Partitions | 4314 to 4316, same saved predictions across views |
| Sensitivity | Exact paired leave-one-trajectory-out min and max for Prefix, no refit. Trimming and balancing are diagnostic only |

Verified all original metrics from saved predictions. [Results](result/RESULTS.md).
