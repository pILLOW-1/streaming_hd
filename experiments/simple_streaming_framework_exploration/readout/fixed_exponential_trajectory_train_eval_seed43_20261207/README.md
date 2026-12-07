# Fixed exponential (trajectory batch): selected-checkpoint TRAIN evaluation

Measure the TRAIN/VAL/TEST gap using the previously accepted checkpoints. New inference is restricted to TRAIN. VAL and TEST values below are copied from the original accepted records; neither split is replayed.

|Configuration|Model|Domains|Status|
|---|---|---|---|
|Fixed exponential (trajectory batch), frozen joint-VAL checkpoint|Qwen|Math, Science, Logic, Multi-hop, Factuality|COMPLETE|

|Training / evaluation parameter|Value|
|---|---|
|New training updates|0|
|Selection|Original joint-VAL layer and epoch; no reselection|
|Features|Original unnormalized FP32 Step exponential3 / Prefix exponential0.003 pools; no normalization or PCA|
|New inference|TRAIN only; CPU FP32;2048-position batches for Logic/Factuality/Science,4096 for Math/Multi-hop|
|New VAL / TEST inference|0 / 0|
|Acceptance|Unchanged checkpoint SHA256; canonical TRAIN IDs/labels/order; unique complete coverage; independent saved-only rank AUROC|
|Metric precision|Original FP32 scores; independent rank sums accumulated in float64|
|Execution|Cetus CPU for Math/Multi-hop; temporary RunPod CPU for Logic/Factuality/Science; completed CPU resources closed|

AUROC (%), same selected checkpoint for every split within a domain. These are overall AUROCs, not A_post. CPU inference retains the original FP32 architecture; cross-device bitwise identity is not claimed. TRAIN is an in-sample metric, while VAL was used for selection. No threshold is needed for AUROC.

## Step AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (trajectory batch) / TRAIN|83.1468|86.1152|95.8268|96.2081|95.8797|
|Fixed exponential (trajectory batch) / VAL|80.4080|83.4196|94.1400|93.4334|90.0582|
|Fixed exponential (trajectory batch) / TEST|80.5681|85.8362|91.1807|93.7696|90.1062|

## Prefix AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (trajectory batch) / TRAIN|79.4090|80.8940|92.1699|93.8773|97.4101|
|Fixed exponential (trajectory batch) / VAL|70.0246|75.7470|85.7443|91.0150|88.5126|
|Fixed exponential (trajectory batch) / TEST|65.3440|77.6651|85.0255|91.0197|89.1424|

## Frozen selection

|Domain|Layer|Epoch|
|---|---:|---:|
|Math|35|3|
|Science|34|3|
|Logic|47|4|
|Multi-hop|47|6|
|Factuality|47|8|

TRAIN predictions, raw features and weights remain private and retained. Only accepted aggregate metrics, protocol and executable source are public. TRAIN gaps alone do not establish a causal failure mechanism. The Math/Multi-hop supplementary records are also preserved in the [original Cetus extension](../fixed_exponential_trajectory_batch_seed43_20261206/extensions/cetus_math_multihop_20261206/train_metrics/README.md).
