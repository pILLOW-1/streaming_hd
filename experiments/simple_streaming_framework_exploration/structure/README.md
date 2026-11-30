# Simple Streaming: structure exploration

Maintain changes to the detector structure here. Keep fixed-exponential Simple Streaming as the matched control and add one motivated structural design per experiment. Readout/pooling changes belong in separate exploration records. Each configuration has a dedicated subdirectory with motivation, configuration and training tables, protocol, executable source and accepted result index.

## Experiment index

| ID | Configuration | Domains | Status | Records |
|---|---|---|---|---|
| previous_state_conditioned_seed43_20261130 | Previous predicted Prefix state mixes two linear conditional Prefix heads | Qwen Logic, Fact | Independently CPU accepted | [Experiment](previous_state_conditioned_seed43_20261130/README.md), [results](previous_state_conditioned_seed43_20261130/result/RESULTS.md) |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | **92.27** | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | **92.27** | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 |  | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | **91.19** |  | **90.36** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | **89.05** |
| Simple Streaming (fixed exponential) |  |  | 84.04 |  | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** |  | **89.77** |


Best baseline includes Streaming and excludes this framework and A2. It is the per-domain/task maximum over accepted baseline results, not one model. Blank cells remain unfinished. [Baseline provenance](../references/baselines_seed43.json); [fixed Simple control](../fixed_exponential_seed43_20261130/README.md). No new execution is authorized by this index.
