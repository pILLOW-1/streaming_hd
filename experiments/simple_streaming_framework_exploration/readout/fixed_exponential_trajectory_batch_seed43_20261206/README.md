# Fixed exponential: whole-trajectory batch control

Motivation: isolate the batch-organization change in the causal token encoder comparison. Preserve the original fixed representations, model initialization and objective.

| Configuration | Pooling / heads | Only change | Status |
|---|---|---|---|
| Fixed exponential, trajectory batch | Original raw Step/Prefix exponential pools; separate linear heads | Whole-trajectory batches matching causal64L1 | COMPLETE_INDEPENDENTLY_ACCEPTED |

| Training parameter | Setting |
|---|---|
| Models / domains | Qwen3.8-27B; Logic, Fact, Science;64 independent layers/domain |
| Labels / split | Canonical corrected question-family random6:2:2 seed43 |
| Pooling | FP32 original step_exp3 and prefix_exp0.003, full original visible Prefix |
| Initialization / parameters | Original fixed-exponential seed42 initialization;10242 parameters |
| Objective / optimizer | Original three-state CE;Adam lr0.001 wd0.0001;max100epochs;patience10 |
| Batch | Same numpy trajectory permutation as causal64L1; complete trajectories until at least256 supervised positions, allowing overflow; per-position mean |
| Selection | Joint VAL mean Step/Prefix AUROC,AP,lower marginal BCE across64 layers |
| TEST | Frozen selected detector once/domain; independent saved-prediction verification |
| Resources | At most four4090 or same-budget alternatives;3.56USD/hour,hard1hour;close immediately |

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|Streaming|79.75||89.22|92.27|88.55|
|Best baseline (saved reference)|79.75|86.34|90.28|92.27|88.55|
|Simple Streaming (fixed exponential)|79.53||90.44|93.52|90.19|
|Fixed exponential (trajectory batch)||85.84|91.18||90.11|

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|Streaming|67.72||83.96|91.64|88.89|
|Best baseline (saved reference)|67.72|73.98|83.96|91.64|89.05|
|Simple Streaming (fixed exponential)|61.34||84.04|90.78|89.00|
|Fixed exponential (trajectory batch)||77.67|85.03||89.14|

## A_pre / A_post

|Domain|Selected layer|Step A_pre|Step A_post|Prefix A_pre|Prefix A_post|
|---|---|---|---|---|---|
|Logic|47|93.26|86.53|93.69|53.25|
|Factuality|47|93.14|87.35|93.97|69.72|
|Science|34|90.77|84.46|93.26|66.11|

Strictly earlier retained Prefix=1 defines post; full positive pool fixed. Source features are reused without generator inference. Extra model replay is waived by direct human instruction. No mechanism conclusion from a single seed.

## Batch intervention audit

Complete trajectories deliberately allow variable batch size and fewer optimizer updates per epoch. First five epoch profiles:

|Domain|TRAIN trajectories|TRAIN positions|Original position-batch updates/epoch|Trajectory-batch updates/epoch|Mean positions/batch|
|---|---:|---:|---:|---:|---:|
|Logic|47|93.26|86.53|93.69|53.25|
|Factuality|47|93.14|87.35|93.97|69.72|
|Science|34|90.77|84.46|93.26|66.11|

This control isolates the complete batch-policy change, including correlation, variable batch size and update count; it does not separately identify these components. Science has no accepted saved position-batch fixed-exponential result in this reference snapshot.

## Completion

All three domains completed64 independent candidates and one frozen TEST per domain, followed by independent saved-only acceptance. Logic selectedL47, FactL47, ScienceL34. Four owned pods are deleted with actual account absence verified, before the original one-hour cap; existing volume and original features retained. File-cache accounting was corrected in the scheduler only; live fits were adopted without worker signals or changed scientific code. No fit failures were observed. Completed cards retired early when all remaining tasks were already owned.
