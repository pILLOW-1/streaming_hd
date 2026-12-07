# Fixed exponential trajectory-batch: Cetus Math and Multi-hop

This extension adds Math and Multi-hop to the accepted Qwen whole-trajectory batch control. It changes only batch organization relative to the frozen fixed-exponential setting. Original raw FP32 exponential pools, two linear heads, initialization, CE3, optimizer and joint VAL selection are preserved. The complete batch-policy intervention includes correlated positions, overflow batches and a different number of optimizer updates per epoch; these components are not isolated separately.

|Training parameter|Setting|
|---|---|
|Domains/candidates|Qwen Math and Multi-hop;64 independent layers per domain|
|Split/training seed|Corrected canonical question-family seed43 / seed42|
|Pools|Unnormalized FP32 Step exponential3 and Prefix exponential0.003|
|Parameters|Original separate linear heads;10242 parameters|
|Batch|numpy.default_rng(42), one trajectory permutation each epoch; accumulate complete trajectories until at least256 supervised positions; overflow allowed, no trajectory splitting|
|Loss/update|Original N/U/R CE3, mean over actual batch positions; one Adam update|
|Optimizer|Adam lr0.001, weight decay0.0001, FP32;max100epochs,patience10|
|Selection/TEST|Joint VAL mean AUROC/AP/lower BCE; one frozen selected TEST/domain|
|Verification|All64 saved VAL files independently checked; frozen TEST IDs, labels, coverage and AUROC/AP independently checked; no model replay|
|Execution|One continuous all-layer PBS owner per domain; measured safe layer concurrency and automatic refill; private captured COPY of already accepted pools; originals retained|

Both domains completed64 candidates, one frozen TEST, and independent saved-prediction acceptance. All four training/acceptance PBS tasks exited0. Multi-hop met the original deadline; Math missed it. Scientific settings and fit budgets were preserved. Detailed timing is recorded in [EXECUTION.json](EXECUTION.json).

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (whole-trajectory batch)|80.5681|85.8362|91.1807|93.7696|90.1062|

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---:|---:|---:|---:|---:|
|Fixed exponential (whole-trajectory batch)|65.3440|77.6651|85.0255|91.0197|89.1424|
## Selection and saved prediction diagnostics

|Domain|Selected layer/epoch|Step A_pre|Step A_post|Prefix A_pre|Prefix A_post|
|---|---|---:|---:|---:|---:|
|Math|L35e3|91.7742|79.5832|95.4117|57.5361|
|Multi-hop|L47e6|96.3121|92.3888|95.9256|71.4258|

History is strictly earlier retained Prefix=1, using a fixed full positive pool. These are saved-score diagnostics, with no additional detector forward pass. Five-domain values reference the original accepted Logic/Factuality/Science results, which are preserved. This extension is separate from the original135 baseline cells and HaMI Prefix15; it does not restore cancelled HaMI previous-state experiments.

The parent experiment reports and shared readout index were temporarily reserved by another publisher. This extension publishes its own immutable result index and complete five-domain comparison without rewriting those reserved reports.

## Frozen-model TRAIN supplement

[TRAIN Step/Prefix AUROC](train_metrics/README.md) uses the previously frozen selected checkpoints without retraining or additional VAL/TEST inference. Original TEST results above are unchanged.
