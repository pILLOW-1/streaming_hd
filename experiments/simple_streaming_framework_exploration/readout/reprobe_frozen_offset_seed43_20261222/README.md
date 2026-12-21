# Qwen Step correction with frozen error-state filter

Test whether within-step interactions correct remaining errors without changing the original detector weights.

|Configuration|Step|Events|
|---|---|---|
|WD|Saved Exp3 linear|Saved current-step heads|
|FrozenOffset|WD error logit plus scaled ReProbe residual|Same frozen heads|

|Parameter|Value|
|---|---|
|Layers Logic / Fact / Science|48 / 47 / 47|
|Split / initialization|43 / 42|
|Encoder|512-wide ReProbe, 16 heads, one layer, masked mean and MLP with zero final layer|
|Updates|AdamW 0.0005, WD 0.1 excluding bias and 1D parameters, clip 1, 5% warmup then linear decay|
|Batch / duration|128 shuffled steps, historical length packing, five epochs, unweighted Step BCE|
|Scale|0, 0.125, 0.25, 0.5, 1|

Use ordered retained_original_step_ids on every split. Reset state by trajectory. Generator features retain original text. Labels only serve as targets and metrics. Independent domain fits. Require both VAL AUROCs to match or beat WD. Maximize the smaller gain, then the sum, then prefer a smaller scale and earlier epoch. Freeze before TEST. Reuse saved WD predictions for fallback. No extra model replay by user instruction.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
