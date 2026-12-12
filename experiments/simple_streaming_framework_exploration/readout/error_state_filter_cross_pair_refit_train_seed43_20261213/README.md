# Cross-trajectory refit

Most unresolved versus recovered comparisons span trajectories. Test whether fitting the exact cross-trajectory squared probability gap helps a single detector distinguish old errors from recovered histories.

| Configuration | Refit objective |
|---|---|
| Base | No refit |
| Refit | Original Step and Prefix BCE |
| Oldpair | Refit plus 0.25 times the mean squared deviation from a positive minus negative gap of 0.5 on Prefix. Both positions have a prior positive Prefix and negative Step. Positive has unresolved Prefix and negative has recovered Prefix |
| Dualpair | Oldpair plus the same penalty on Step with all Step positives against Step negatives with prior positive Prefix |

| Parameter | Value |
|---|---|
| Features | Qwen Logic L48, Fact and Science L47. Ordered retained steps only. No target inputs. Stop gradient from Prefix to Step |
| Base | Seed 42, Adam 0.001, WD 0.01, 20 epochs, whole trajectories targeting 256 steps |
| Refit | Clone the selected base. Fresh Adam 0.0001, WD 0.01, 12 full-fit updates. Exclude same-trajectory pairs. Check values and gradients against explicit pairs |
| Selection | TRAIN family partitions 4320 to 4322, 60/20/20. Fit on 60%, maximize summed Step and Prefix AUROC on inner dev including refit update zero, then evaluate the internal audit once. Repeats may overlap. No official VAL or TEST |

Three repeated TRAIN screens per domain verified. [Results](result/RESULTS.md).
