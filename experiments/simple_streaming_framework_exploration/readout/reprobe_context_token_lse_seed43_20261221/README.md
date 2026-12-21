# Contextual token scoring with LogSumExp
Does scoring contextual tokens before pooling improve Step AUROC over the archived ReProbe readout?

| Configuration | Token encoder | Readout |
|---|---|---|
| LSE | ReProbe projection and bidirectional within-step Transformer | Original MLP per token, uniform log-mean-exp of correctness logits with learned positive temperature initially 1 |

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
