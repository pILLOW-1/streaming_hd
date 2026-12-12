# Temporal residuals on Qwen Science

Test whether profile changes distinguish an abrupt new mistake from a continuation. The first-order token-profile Step logit is a frozen offset within one detector. Fresh L32 heads learn a Step residual and two transitions.

| Configuration | Input |
|---|---|
| Reference | Current-step WD 0.01 |
| Offset | Frozen L47+32 profile-change offset plus a zero-initialized Step correction on L32 |
| Temporal | Also use absolute changes and products of successive changes of the 79 profile features for all three heads. Zero history at each trajectory start. Clip to ±5. |

| Parameter | Setting |
|---|---|
| Seeds | Split 43, training 42 |
| Loss | Prefix BCE, with Step BCE and detached Step probability |
| Optimizer | Adam 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained positions |
| Epoch selection | Prefer gains on both overall metrics and Prefix post, Step post loss within 0.05 pp and both pre losses within 1 pp. Rank by Prefix overall plus half post. Fallback mean AUROC, AP and lower BCE. Maximum 100 epochs, patience 10 |

Only ordered retained IDs enter detector history. Generator features reflect original text. Labels are targets only. No TEST.

Both fits verified on VAL. [Results](result/RESULTS.md).
