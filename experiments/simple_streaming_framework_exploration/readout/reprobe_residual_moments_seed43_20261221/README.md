# Residual statistics for ReProbe Step
Test whether the distribution of contextual token deviations adds information beyond the masked mean. Preserve the original mean classifier and zero-initialize each added final linear layer.

|Arm|Correction to correctness logit|
|---|---|
|E1|Linear projection of population variance|
|E2|Linear projection of mean transformed deviations (512-128-128 GELU MLP)|
|E3|640-128-1 GELU MLP on the mean and E2 statistics|

|Setting|Value|
|---|---|
|Logic / Fact / Science|47 / 48 / 49|
|Split / fit seed|43 / 42|
|Fused AdamW|0.0005, decay 0.1 except biases and vectors, clip 1|
|Schedule|5 epochs, 5% warmup, linear decay|
|Batch|128 steps, stable length sorting, historical microbatches|
|BCE|correct class weight 3, negate logits for error scores|

Ordered retained_original_step_ids only, original frozen text features and IDs. Each step starts fresh. Labels are targets only. Select by Step VAL AUROC, AP, lower BCE. One frozen TEST, replay waived by instruction. No Prefix probe. Weighted logits are ranking scores.
Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
