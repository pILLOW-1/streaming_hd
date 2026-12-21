# Conditional evidence for Qwen Step detection
Test whether a separately estimated pre-token correctness logit improves the incremental classifier over cumulative supervision.

|Arm|Step prediction|Auxiliary training losses|
|---|---|---|
|CDR|Initial scalar plus summed E3 token increments|History correctness BCE and detached history logit plus current increment BCE. Average each over valid tokens per step. All three coefficients are 1.|

The projected token is paired with the previous causal Transformer state. The prior MLP reads the latter only, with a learned scalar for empty history. Auxiliary losses share the encoder. Offset detachment stops gradients through the prior logit only. Inference uses no auxiliary MLP. The class weight is common to all losses. Increment logits are learned scores, not verified likelihood ratios.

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
