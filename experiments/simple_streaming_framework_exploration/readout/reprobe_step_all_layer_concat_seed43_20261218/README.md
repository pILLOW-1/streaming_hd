# ReProbe Step with concatenated decoder layers

Test whether a shared token projection can use evidence across depths. Keep the single-layer baseline separate.

Use the upstream [UncertaintyHeadClaim](https://github.com/ReProbe/ReProbe/blob/fac0c16da74d55f71cc9fa469cc08e88c9604ee4/luh/heads/uncertainty_head_claim.py) and [hidden-state settings](https://github.com/ReProbe/ReProbe/blob/fac0c16da74d55f71cc9fa469cc08e88c9604ee4/configs/train_uhead_claim_hs.yaml). Load the original class and its base constructor without the Hub dependencies. Call the original tensor path on one unpadded retained step per claim. The official projection includes LayerNorm, GELU and dropout. The class adds the entity embedding before the encoder. The benchmark supplies cached original decoder outputs 1 through 64 instead of the YAML example's last layer. It uses local seed43 splits, an effective batch of 32 steps, frozen-generator features and the project's checkpoint selection protocol. Training uses the project runner. This is an adaptation to the benchmark, not an end-to-end replay of upstream generations.

|Configuration|Token input|Scope|Status|
|---|---|---|---|
|ReProbe (all layers)|Decoder outputs 1 through 64 concatenated in order|Qwen Logic, Fact, Science|2/3 accepted|

|Parameter|Value|
|---|---|
|Split / fit seeds|43 / 42|
|Projection|327680 to 1024 to 512|
|Encoder|1 layer, 16 heads, masked step mean|
|Optimizer|AdamW, lr 0.0005, decay 0.1, gradient norm cap 1|
|Schedule|3 epochs, 5% warmup, linear decay|
|Batch|4 steps, 8 accumulation steps|
|Correct-step weight|3|

Use only ordered retained original step IDs with frozen original tokens. Labels are targets only. Fit independently per domain. Select epoch by VAL AUROC, AP, then lower BCE. Freeze and score TEST once. Independently verify saved IDs, coverage and AUROC. Extra replay waived.

## Step TEST AUROC (%)

|Configuration|Logic|Fact|Science|
|---|---|---|---|
|ReProbe (all layers)|80.568|89.280||

## Prefix TEST AUROC (%)

|Configuration|Logic|Fact|Science|
|---|---|---|---|
|ReProbe (all layers)||||

Prefix is outside this Step baseline.
