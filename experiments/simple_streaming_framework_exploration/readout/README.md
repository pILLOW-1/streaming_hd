# Simple Streaming: readout exploration

Explore historical readout changes under the corrected-label seed43 protocol. Each experiment keeps its motivation, training parameters, selection protocol and verified results. Reuse accepted controls without refitting.

| ID | Configuration | Domains | Status | Records |
|---|---|---|---|---|
| relation_readout_r64_k4_seed43_20261130 | Causal relation readout r64 k4 | Qwen Logic, Fact | Independently CPU accepted | [Experiment](relation_readout_r64_k4_seed43_20261130/README.md), [results](relation_readout_r64_k4_seed43_20261130/result/RESULTS.md) |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 | **93.52** | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |
| Simple Streaming (relation readout r64 k4) |  |  | **91.55** |  | 90.08 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) |  |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** | 90.49 | **89.77** |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |
| Simple Streaming (relation readout r64 k4) |  |  | 81.98 |  | 89.66 |

Structural controls are maintained in [structure/](../structure/README.md). Best baseline includes Streaming. Missing cells remain empty; no additional domains are authorized by this record.
