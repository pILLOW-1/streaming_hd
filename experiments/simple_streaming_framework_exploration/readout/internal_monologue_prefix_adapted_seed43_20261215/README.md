# MIM Prefix

Compare [this readout](https://arxiv.org/pdf/2605.18549) on the retained reasoning steps. Each model and domain is trained separately. Use ordered retained original step IDs, original frozen features and labels only as targets. Select by own VAL, then evaluate TEST once. Additional replay waived.

|Configuration|Level|Split seed|Fit seed|
|---|---|---|---|
|MIM|prefix|43|42|

|Training parameter|Value|
|---|---|
|epochs|5|
|lr|0.001|
|weight_decay|0.01|
|batch|32|
|warmup|0.05|
|schedule|cosine|
|hidden|[1024, 512, 256]|

14/15 independently verified. Blank cells are pending. [Result index](result/index.json)

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|MIM / Qwen||||||
|MIM / DeepSeek||||||
|MIM / Gemma||||||

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|MIM / Qwen||74.175|82.296|92.248|89.918|
|MIM / DeepSeek|**89.160**|**92.477**|**93.593**|89.301|76.981|
|MIM / Gemma|88.926|78.176|82.093|**93.536**|**92.631**|
