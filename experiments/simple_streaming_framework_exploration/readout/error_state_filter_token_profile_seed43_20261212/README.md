# Within-step token score profiles

A pooled step can hide brief spikes and reversals. Project each retained token onto frozen TRAIN directions for new error, correction and re-entry. Implementation deviation. Both sets of directions were applied to the same selected-layer token states. The second set was trained at layer 32. This measures cross-depth projection only and is excluded from the aligned experiment. Fit one detector per domain with the original recurrence and stop-gradient.

| Configuration | Per-step features |
|---|---|
| Reference | Archived WD 0.01 detector |
| Profile | Current profile |
| Innovation | Current profile and change from preceding retained step. Reset to zero history at every trajectory |

The profile uses the first, last, mean, standard deviation, minimum, maximum, 10th, 50th and 90th percentiles, final minus initial quarter mean, mean absolute change and extreme signed changes. Append log one plus token count once. Standardize the resulting 79 coordinates using TRAIN only and clip at six standard deviations.

| Parameter | Setting |
|---|---|
| Qwen hidden states | Logic 48, Fact and Science 47 |
| Seeds | Split 43 and training 42 |
| Loss | Step and Prefix BCE. Detach Step in the recurrence |
| Optimizer | Adam 0.001, WD 0.01, trajectory batches targeting 256 retained steps |
| Selection | Prefer unchanged or better Step overall and post, both pre drops within 1 pp, better Prefix overall and post. Rank by Prefix overall plus half post, fallback mean AUROC, AP and lower BCE. Patience 10, at most 100 epochs |

Only ordered retained step IDs enter detector history. The generator keeps original text. Labels only serve as targets. No TEST. The original directions were fitted on TRAIN, so in-sample overconfidence is a possible limitation.

All six fits verified on VAL. [Results](result/RESULTS.md).
