# Incremental evidence for Qwen Step detection
Test conditional token evidence and within-step supervision.
|Arm|Token evidence|
|---|---|
|E0|Historical ReProbe, masked mean|
|E1|Projected token MLP scores summed with learned intercept|
|E2|E1 with previous causal Transformer context|
|E3|E2 plus length-normalized cumulative BCE including endpoint, lambda 1|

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
