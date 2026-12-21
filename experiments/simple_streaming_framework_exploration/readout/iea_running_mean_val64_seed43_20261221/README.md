# Incremental evidence aggregation
Test whether sequential updates improve new-error detection.

|Configuration|Context|Readout|
|---|---|---|
|IEA|Strict previous-token mean within each retained step, zero at start|10240 to 128 GELU to 1. Sum signed increments plus learned intercept and log length.|

|Parameter|Value|
|---|---|
|Model|Qwen, independent Logic, Factuality, Science|
|Split / training seed|43 / 42|
|Training|Adam 0.001, WD 0.01, shuffled complete trajectories reaching 256 steps|
|Loss|Mean cumulative BCE over tokens per step, then mean across steps|
|Epochs|100 maximum, patience 10|
|Selection|Step VAL AUROC, AP, lower BCE, earlier epoch at fixed layers Logic 48, Factuality 47, Science 47. User superseded search before training|

Use ordered retained_original_step_ids only on original frozen features. Labels only as targets. Preserve original IDs. One frozen TEST per domain after full selection. Additional replay waived. No Prefix task.
Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
