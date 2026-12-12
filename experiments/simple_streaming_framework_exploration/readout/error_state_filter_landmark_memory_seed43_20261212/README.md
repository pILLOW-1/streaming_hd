# Landmark memory for Qwen

Can the detector distinguish a new error from content already present in the trajectory? Compare a nonlinear Step feature against the same feature split into new and repeated evidence. Keep the three current-step heads and the original scalar recurrence.

| Configuration | Extra inputs to the three linear heads |
|---|---|
| Reference | Archived current-step filter |
| Landmark | Current activation z |
| Memory | Concatenated novelty and repetition |

Sample 1,024 TRAIN positions without labels as landmarks. Center and scale each coordinate on TRAIN. Compute cosine similarity to each landmark, standardize each similarity on TRAIN, subtract one and clip to [0, 3]. Apply a common scalar matching the mean squared norm of raw step features on TRAIN. For each coordinate, repetition is the minimum of current activation and its earlier trajectory maximum, initially zero. Novelty is the remainder.

| Training parameter | Value |
|---|---|
| Model | Qwen, one detector per domain and variant |
| Fixed layer | Logic 48, Fact 47, Science 47 |
| Split and training seeds | 43 and 42 |
| Initialization | Fresh original heads and zero extra coefficients |
| Loss | Step and Prefix BCE. Stop Step gradients in the recurrence |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained steps |
| Fallback selection | Mean VAL AUROC, then AP, then lower BCE. Patience 10, maximum 100 epochs |

Use only ordered retained original step IDs on both splits. Labels are targets only. Frozen generator features retain the original text. No TEST.

The revised exploratory screen allows each pre AUROC to fall by at most 1 pp and prioritizes large gains in both post and overall AUROC. Prefer epochs with nondecreasing Step overall and post, both pre losses within 1 pp, and improving Prefix overall and post against the archived WD filter on VAL. Rank feasible epochs by the Prefix overall gain plus half its post gain. Use the original mean AUROC rule for ties or if none qualifies. The targets are 1 pp above the best baseline for Step and a provisional 3 pp for Prefix. Comparing VAL changes to the remaining published gaps is a sensitivity check only.

All six independent fits verified on VAL. [Results](result/RESULTS.md).
