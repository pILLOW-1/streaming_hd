# Fixed exponential (trajectory batch): selected-checkpoint TRAIN evaluation

Measure the TRAIN/VAL/TEST gap using the previously accepted checkpoints. New inference is restricted to TRAIN. VAL and TEST values below are copied from original accepted records; neither split is replayed.

|Configuration|Model|Domains|Status|
|---|---|---|---|
|Fixed exponential (trajectory batch), frozen joint-VAL checkpoint|Qwen|Math, Science, Logic, Multi-hop, Factuality|PARTIAL; accepted Factuality, Logic|

|Training / evaluation parameter|Value|
|---|---|
|New training updates|0|
|Selection|Original joint-VAL layer and epoch; no reselection|
|Features|Original FP32 e_t/c_t, unchanged fixed exponential pooling; no normalization/PCA|
|New inference|TRAIN only; CPU FP32 for Logic, Factuality, Science|
|New VAL / TEST inference|0 / 0|
|Acceptance|Checkpoint SHA256; original TRAIN IDs/labels/order; unique complete coverage; independent saved-only rank AUROC|
|Temporary RunPod budget|One CPU, at most 1 hour / USD 0.50; observed USD 0.26/hour; delete immediately after return|

AUROC (%). Each entry uses its domain's selected checkpoint. Blank TRAIN cells are pending, not zero. These are overall AUROCs on the original splits, not A_post. CPU inference retains FP32 and the original architecture; cross-device bitwise identity is not claimed.

## Step AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (trajectory batch) / TRAIN|||95.83||95.88|
|Fixed exponential (trajectory batch) / VAL|80.41|83.42|94.14|93.43|90.06|
|Fixed exponential (trajectory batch) / TEST|80.57|85.84|91.18|93.77|90.11|

## Prefix AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (trajectory batch) / TRAIN|||92.17||97.41|
|Fixed exponential (trajectory batch) / VAL|70.02|75.75|85.74|91.02|88.51|
|Fixed exponential (trajectory batch) / TEST|65.34|77.67|85.03|91.02|89.14|

## Frozen selection

|Domain|Layer|Epoch|
|---|---:|---:|
|Math|35|3|
|Science|34|3|
|Logic|47|4|
|Multi-hop|47|6|
|Factuality|47|8|

TRAIN predictions, raw features and weights remain private. Only aggregate accepted metrics, protocol and executable source are published. TRAIN inference assesses the selected model in-sample; these gaps alone do not establish a causal failure mechanism.
