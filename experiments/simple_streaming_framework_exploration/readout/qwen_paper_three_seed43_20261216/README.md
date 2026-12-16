# Qwen paper baselines

Compare a step-local readout and two prefix readouts using the same frozen generator and split. Retain only ordered retained_original_step_ids before detection on every split. The frozen representations encode the original text. Labels are targets only.

|Configuration|Readout|Level|
|---|---|---|
|ReProbe|512-wide within-step Transformer, 16 heads|Step|
|MIM|Token MLP, cumulative coordinate maximum|Prefix|
|RSP|Break and repair MLPs on adjacent last tokens|Prefix|

|AdamW|Epochs|LR|Decay|Batch|Schedule|
|---|---:|---:|---:|---:|---|
|ReProbe|5|0.0005|0.1|128 steps|linear, 5% warmup|
|MIM|5|0.001|0.01|32 trajectories|cosine, 5% warmup|
|RSP|2|0.000005|0.01|32 trajectories|constant|

Seed 43 split, RNG 42. Independent 64-layer search per method and domain. VAL AUROC, AP, lower BCE. One selected TEST per cell. Independent saved-score verification, extra model replay waived. 9/9 independently verified. [Result index](result/index.json)

## Step TEST AUROC (%)

|Method|Logic|Fact|Science|
|---|---|---|---|
|ReProbe|91.563|88.944|88.676|
|MIM||||
|RSP||||

## Prefix TEST AUROC (%)

|Method|Logic|Fact|Science|
|---|---|---|---|
|ReProbe||||
|MIM|82.296|89.918|74.175|
|RSP|83.406|87.562|75.173|
