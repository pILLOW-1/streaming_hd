# Order-preserving error-state filter
Measure whether preventing negative state transmission improves post-error discrimination on Qwen.

| Configuration | Step | Correction | Re-entry |
|---|---|---|---|
| OP | sigmoid of current step logit | g(1-s) | gs |

Both g and s are sigmoid linear heads on the same fixed exponential step pool. Each trajectory starts with zero unresolved and recovered mass. Step probabilities are detached in the recursion. Only ordered retained original IDs enter detection. Step and Prefix labels serve as targets.

| Parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Domains | Logic, Factuality, Science independently |
| Layers | 1 through 64 independently |
| Batch | Complete shuffled trajectories, at least 256 positions except tail |
| Objective | Step BCE + Prefix BCE |
| Adam | LR 0.001, weight decay 0.01 |
| Epochs | 100 maximum, patience 10 |

Rank by VAL mean AUROC, mean AP, lower BCE and lowest layer. One frozen TEST per domain. Additional inference waived by user. Report overall, pre and post alongside archived WD 0.01.

Verified domains include Logic, Factuality, Science. See [results](result/RESULTS.md).
