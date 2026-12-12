# Cross-fitted score residuals on Qwen Logic and Fact

Preserve the original trajectory context (L48 Logic, L47 Fact) and train zero-initialized changes to Step and conditional persistence logits. Inputs are frozen WD scores and token profiles from that layer and L32. Reuse stored VAL predictions and replace TRAIN anchor logits with five-fold out-of-fold scores for both tasks. Each auxiliary fit excludes whole trajectories, uses training seed 42, fold seed 43 and the archived epoch count. Full-TRAIN token projections stay fixed. This isolates the logits only. Step always uses a linear change on current inputs and first differences. Prefix uses detached Step. No cross-domain data.

| Configuration | Conditional persistence change |
|---|---|
| Reference | None, archived WD 0.01 |
| Linear | Current inputs and first differences |
| Recurrent | Causal GRU with 24 units reset at trajectory starts |

The pair loss compares unresolved and recovered clean steps with prior error history in the same trajectory. Weight 0.1. Within-trajectory evaluation keeps all clean positives against recovered negatives (28 Logic and 42 Fact trajectories). Conditional logits use epsilon 1e-6 and the lower floor maps to zero.

| Parameter | Setting |
|---|---|
| Seeds | Split 43, training 42 |
| Loss | Prefix BCE plus pair loss, with trainable Step BCE and detached Step probability |
| Optimizer | Adam 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained positions |
| Epoch selection | Prefer gains on both overall metrics and Prefix post, Step post loss within 0.05 pp and both pre losses within 1 pp. Rank by Prefix overall plus half post. Fallback mean AUROC, AP and lower BCE. Maximum 100 epochs, patience 10 |

Only ordered retained IDs enter detector history. Generator features reflect original text. Labels are targets only. No TEST.

All four fits verified on VAL. [Results](result/RESULTS.md).
