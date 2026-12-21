# Error-state filter with Step OT residual
Test whether a distributional correction to Step evidence helps Prefix under the original error-state filter.

|Arm|Step|Events|
|---|---|---|
|OT|Exp3 linear logit plus gamma times clean minus error transport cost|Unchanged Exp3 linear correction and re-entry heads|

|Setting|Value|
|---|---|
|Qwen Logic / Fact / Science|48 / 47 / 47|
|Split / fit seed|43 / 42|
|Adam|0.001, weight decay 0.01|
|Batch|Complete shuffled trajectories, threshold 256 positions|
|Loss|Unweighted Step and Prefix BCE, Step detached in both updates|
|OT only|Uniform token mass, RMS-normalized 5120-D tokens, 8 standard normal trainable prototypes per class, squared distance divided by sqrt(10) for width scaling, epsilon 32, 20 Sinkhorn iterations, gamma starts at zero|
|Training|100 epochs maximum, patience 10|

Use ordered retained_original_step_ids only on all splits. Frozen token states follow original text. Keep original IDs. Labels are targets only. Select one epoch by mean Step and Prefix VAL AUROC, then AP and lower BCE. One frozen TEST per domain, extra replay waived by instruction.
Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
