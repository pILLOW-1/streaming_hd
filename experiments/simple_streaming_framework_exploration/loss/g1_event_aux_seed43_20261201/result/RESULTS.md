# Verified Qwen g1 event supervision results

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.

## Motivation

Directly supervise continuation versus correction in the erroneous-history Prefix branch. The auxiliary gradient bypasses the predicted-history mixture weight; the model, initialization and inference remain identical to the previous-state-conditioned control. This is a loss-only exploration, independent of readout and structural changes.

| Configuration | Forward model | Training loss | Parameters |
|---|---|---|---:|
| Previous-state conditioned control | Original detached own previous Prefix gate | Original three-state CE |15363|
| g1 event supervision | Identical | Original CE + masked plain BCE(g1, Prefix), lambda=1 |15363|

The mask requires the valid label at the immediately preceding original step to be Prefix=1 and current Step=0. Gold history selects supervision positions only and never enters forward gates. If that preceding original label is excluded, do not substitute the preceding retained step. Empty-mask batches contribute zero. No g0 auxiliary term, positive weighting or lambda search.

## Training parameters

| Parameter | Setting |
|---|---|
| Data | Corrected whole-family Random6:2:2 seed43; same IDs and labels as control |
| Candidates |64 independent layers/domain;128 fits |
| Initialization | Fresh matched training seed42, copied Prefix branches; no trained warm start |
| Inputs | Original fixed exponential e/c, all original steps for own-state rollout |
| Batch |256 shuffled supervised positions |
| Optimizer |Adam lr0.001, weight_decay0.0001 |
| Epochs |Max100, patience10 |
| Selection |Joint VAL mean AUROC, then mean AP, then lower marginal BCE |
| TEST |Selected frozen model once/domain; all further checks from saved predictions |
| Execution |Two RunPod4090 cards on retained1TB volume; measured safe independent layer concurrency and automatic refill; finish then close cards |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | | |90.44| |90.19|
| Simple Streaming (previous-state conditioned) | | |91.19| |90.36|
| Simple Streaming (g1 event supervision) |  |  | 90.78 |  | 90.36 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | | |84.04| |89.00|
| Simple Streaming (previous-state conditioned) | | |84.88| |89.77|
| Simple Streaming (g1 event supervision) |  |  | 85.17 |  | 89.18 |

Missing cells remain empty. Main framework tables remain fixed-exponential only. No motivation-document adoption or mechanism conclusion.