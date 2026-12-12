# Within-trajectory ranking on Qwen Science

Train on pairs of unresolved and Prefix-negative steps from the same trajectory with no new error on either side. This broad control includes never-wrong negatives. The strict recovery experiment is separate. Use all such pairs and average softplus of negative minus positive Prefix logits within each eligible trajectory, then average over eligible trajectories in the batch. Skip empty sets. Frozen profile Step, fresh L32 event heads. One detector per configuration.

| Configuration | Pair weight |
|---|---|
| Reference | Original current-step WD 0.01 |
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

Both fits verified on VAL. [Results](result/RESULTS.md).
