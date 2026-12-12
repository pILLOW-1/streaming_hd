# Adjacent transition supervision on Qwen Science

Train on pairs of unresolved and recovered steps from the same trajectory with no new error on either side. Require an earlier positive Prefix for both members. For Light and Strong restrict to adjacent retained steps with a Prefix flip in either direction. No cross-product of unrelated pairs. Use all such pairs and average softplus of negative minus positive Prefix logits within each eligible trajectory, then average over eligible trajectories in the batch. Skip empty sets. Frozen profile Step, fresh L32 event heads. One detector per configuration.

| Configuration | Pair weight |
|---|---|
| Reference | Original current-step WD 0.01 |
| Alllight (all distances, archived frozen predictions only) | 0.1 |
| Allstrong (all distances) | 0.5 |
| Light | 0.1 |
| Strong | 0.5 |

| Parameter | Setting |
|---|---|
| Seeds | Split 43, training 42 |
| Loss | Prefix BCE plus pair loss, with constant Step BCE and detached Step probability |
| Optimizer | Adam 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained positions |
| Epoch selection | Prefer gains on both overall metrics and Prefix post, Step post loss within 0.05 pp and both pre losses within 1 pp. Rank by Prefix overall plus half post. Fallback mean AUROC, AP and lower BCE. Maximum 100 epochs, patience 10 |

Only ordered retained IDs enter detector history. Generator features reflect original text. Labels are targets only. No TEST.

Alllight reuses saved predictions from error_state_filter_within_recovered_ranking_seed43_20261212. Training requires prior Prefix history for both classes. Evaluation matches the earlier diagnostic by keeping all clean-current positives and restricting negatives to recovered steps, yielding 121 eligible trajectories. Requiring history on both sides yields 118. No repeated VAL prediction.

All four fits verified on VAL. [Results](result/RESULTS.md).
