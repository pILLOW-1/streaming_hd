# ReProbe Step

Compare [this readout](https://aclanthology.org/2026.acl-long.536.pdf) on the retained reasoning steps. Each model and domain is trained separately. Use ordered retained original step IDs, original frozen features and labels only as targets. Select by own VAL, then evaluate TEST once. Additional replay waived.

|Configuration|Level|Split seed|Fit seed|
|---|---|---|---|
|ReProbe|step|43|42|

|Training parameter|Value|
|---|---|
|epochs|5|
|lr|0.0005|
|weight_decay|0.1|
|batch|128|
|warmup|0.05|
|schedule|linear|
|pos_weight_correct|3|
|hidden|512|
|encoder_layers|1|
|attention_heads|16|

14/15 independently verified. Blank cells are pending. [Result index](result/index.json)

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|ReProbe / Qwen||88.676|91.563|93.630|88.944|
|ReProbe / DeepSeek|87.518|88.502|92.424|87.751|84.719|
|ReProbe / Gemma|88.948|86.256|92.246|93.826|88.308|

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|ReProbe / Qwen||||||
|ReProbe / DeepSeek||||||
|ReProbe / Gemma||||||
