# Simple Streaming (learnable Prefix over Steps)

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.

## Motivation

Aggregate fixed Step summaries into a Prefix representation with the previous learned scorer and a causal softmax. The aggregation unit changes from tokens to Steps; the comparison does not isolate learnability alone.

| Configuration | Step e | Prefix c | Previous-state gate | Parameters |
|---|---|---|---|---:|
| Previous-state conditioned control | Fixed exponential token pool | Fixed exponential token pool | Detached own previous Prefix |15363|
| Simple Streaming (learnable Prefix over Steps) | Original fixed exponential pool | Previous learnable scorer and causal softmax over e_j, j<=t | Same detached own gate |1327108|

The scorer is exactly Linear(5120,256), SafeBatchNorm(256), ReLU, Dropout(0.3), Linear(256,1). Preserve previous softmax, PyTorch initialization, BN and dropout behavior. No additional positional prior, zero initialization, backbone training, error-memory head, or combined arm. Original control Step/Prefix heads are initialized identically; pooling changes the initial representation.

## Training parameters

| Parameter | Setting |
|---|---|
| Model/domains | Frozen Qwen3.8-27B / Logic, Fact |
| Data | Corrected whole-question-family Random6:2:2 seed43 |
| Candidates |64 independent layers/domain;128 fits/configuration |
| Seed/optimizer |42 / Adam lr.001, weight_decay.0001 |
| Batch |256 shuffled supervised positions; unchanged loss weighting |
| Epochs |100 maximum, patience10 |
| Recurrence |Current parameters, all original Steps, own previous Prefix probability detached, first0 |
| BN/dropout |One scorer evaluation per packed supervised batch and its required original histories; no extra update from gate computation |
| Selection |Joint VAL mean AUROC, then mean AP, then lower mean marginal BCE |
| TEST |Own VAL F1 thresholds; selected frozen model once/domain; saved-prediction-only checks afterward |
| Execution |Four authorized4090, disjoint layer ownership, resource-admitted refill and full-state continuation |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 | **93.52** | **90.36** |
| Simple Streaming (relation readout r64 k4) |  |  | **91.55** |  | 90.08 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 89.54 |  | 90.19 |
| Simple Streaming (learnable Step aggregation) |  |  |  |  |  |
| Simple Streaming (learnable Prefix over Steps) |  |  | 91.31 |  | 89.86 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** | 90.49 | **89.77** |
| Simple Streaming (relation readout r64 k4) |  |  | 81.98 |  | 89.66 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 80.89 |  | 88.77 |
| Simple Streaming (learnable Step aggregation) |  |  |  |  |  |
| Simple Streaming (learnable Prefix over Steps) |  |  | 83.49 |  | 88.42 |

## Runtime validation

Versioned implementations preserve the previous MLP and training contract. V2 caches frozen BF16 token inputs on the GPU; V3 also caches the required frozen FP32 representation and removes unused transfers and produces byte-identical FP32 packed batches; causal Prefix weighted linear readouts use an O(Steps) forward/reverse scan. Synthetic checks compare outputs, all parameter gradients, BN buffers and dropout RNG against the previous direct equations. V1 sources and candidate/checkpoint provenance are retained. Completed candidates are skipped, and continuation preserves optimizer/RNG state and all completed epochs. Main framework tables remain fixed-exponential only.
