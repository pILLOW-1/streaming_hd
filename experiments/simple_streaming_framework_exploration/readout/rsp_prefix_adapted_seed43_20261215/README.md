# RSP Prefix

Compare [this readout](https://arxiv.org/pdf/2609.39220) on the retained reasoning steps. Each model and domain is trained separately. Use ordered retained original step IDs, original frozen features and labels only as targets. Select by own VAL, then evaluate TEST once. Additional replay waived.

|Configuration|Level|Split seed|Fit seed|
|---|---|---|---|
|RSP|prefix|43|42|

|Training parameter|Value|
|---|---|
|epochs|2|
|lr|5e-06|
|weight_decay|0.01|
|batch|32|
|warmup|0|
|schedule|constant|
|dropout|0.1|

15/15 independently verified. Blank cells are pending. [Result index](result/index.json)

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|RSP / Qwen||||||
|RSP / DeepSeek||||||
|RSP / Gemma||||||

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|RSP / Qwen|67.234|75.173|83.406|90.997|87.562|
|RSP / DeepSeek|87.938|91.203|92.238|85.089|70.509|
|RSP / Gemma|89.032|80.076|81.030|91.270|89.069|
