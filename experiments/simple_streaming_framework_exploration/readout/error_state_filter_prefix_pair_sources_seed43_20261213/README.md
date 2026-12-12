# Sources of Prefix ranking errors

Identify which positive steps lose to recovered negatives. Separate within-trajectory and cross-trajectory comparisons. Labels only define audit groups after inference.

| Configuration | Evidence |
|---|---|
| Base | Current-step filter |
| Balanced | Length weighting |
| Recent | Temporal innovation |
| Both | Both changes |

| Parameter | Setting |
|---|---|
| Source | [Frozen TRAIN predictions](../error_state_filter_temporal_kernel_train_seed43_20261213/) from partitions 4317 to 4319 |
| Training | None. Parent used Adam 0.001, WD 0.01, 20 epochs and ordered retained steps |
| Evaluation | Verify saved IDs, targets and both AUROC triplets. Split Prefix positives by current Step label and compare against recovered negatives. Average partition AUROCs equally. No new selection, VAL or TEST |

Verified all original metrics from saved predictions. [Results](result/RESULTS.md).
