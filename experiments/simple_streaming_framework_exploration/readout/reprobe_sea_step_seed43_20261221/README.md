# Selective Evidence Aggregation for Step detection

Does a token-specific gate improve on unconditional self-attention within a reasoning step?

|Configuration|Attention residual|Aggregation|
|---|---|---|
|SEA|Multiply the attention output by a sigmoid gate on the concatenated projected token and attention output. Zero initial gate parameters give 0.5.|Masked mean and the original ReProbe classifier|

|Setting|Value|
|---|---|
|Qwen layers, Logic / Fact / Science|47 / 48 / 49|
|Split / training seed|43 / 42|
|Optimizer|Fused AdamW, LR 0.0005, WD 0.1 except biases and one-dimensional parameters, clip 1|
|Schedule|5 epochs, 5% warmup, linear decay|
|Batch|128 steps, stable length sorting and historical microbatches|
|Loss|Correctness BCE, positive weight 3. Negate logits for error scores.|

Independent fits using ordered retained_original_step_ids and frozen original-context features. Keep original IDs. Labels only as targets. No cross-step input. Select by Step VAL AUROC, AP and lower BCE. One frozen TEST per domain. Check saved predictions without extra model replay, waived by instruction. No Prefix task.
Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
