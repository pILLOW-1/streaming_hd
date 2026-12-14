# Qwen Science · Selective state updates
Do event gates outperform a uniform slowdown at maintaining separation after the first error?
| Arm | Multipliers on the frozen correction and re-entry rates |
|---|---|
| WD | Identity |
| fixed0.05 | 0.05 |
| fixed0.1 | 0.1 |
| risk | Two logistic gates fitted within their respective risk sets |
| all | Two logistic gates fitted on all noninitial positions |
| risk_05 | Risk gates shifted to mean 0.05 on internal holdout |
| all_05 | All-position gates shifted likewise |
| risk_rho | Calibrated risk correction only, other multiplier 0.05 |
| risk_eta | Calibrated risk re-entry only, other multiplier 0.05 |
| all_rho | Calibrated all-position correction only, other multiplier 0.05 |
| all_eta | Calibrated all-position re-entry only, other multiplier 0.05 |

| Training parameter | Setting |
|---|---|
| Source | Qwen Science layer 47, split 43, WD frozen including Step |
| History | Ordered retained_original_step_ids only. Frozen generator reads original text. Labels only define targets and training masks. |
| Gate | Current and preceding exponential pools, centered on fit split and unit normalized times 32, concatenated and divided by sqrt(2) |
| Target | No new Step error and Prefix changes from unresolved to recovered or recovered to unresolved |
| Optimization | Adam 0.001, weight decay 0.01 on slopes, batch 512, seed 42, BCE |
| Selection | One fifth TRAIN trajectories held out with seed 43, best event AUROC over 40 epochs, patience 6 |
| Evaluation | VAL only. All positives vs pre or post negatives. Flip threshold 0.5 on eligible steps. No TEST. |
| Status | [VAL diagnostic complete](result/README.md). No TEST. |
Offline ablation only. Replace both rates with their unlabeled VAL global means at scales 1, 0.05 and 0.1. This uses aggregate future scores and is excluded from model selection.
Mechanism check. Divide both rates by max(1, rho + eta) to remove negative dependence while preserving their ratio. No fitted parameters.

