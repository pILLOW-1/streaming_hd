# Simple Streaming: structure exploration

Maintain changes to the detector structure here. Keep fixed-exponential Simple Streaming as the matched control and add one motivated structural design per experiment. Readout/pooling changes belong in separate exploration records. Each configuration has a dedicated subdirectory with motivation, configuration and training tables, protocol, executable source and accepted result index.

## Experiment index

| ID | Configuration | Domains | Status | Records |
|---|---|---|---|---|
| previous_state_conditioned_seed43_20261130 | Previous predicted Prefix state mixes two linear conditional Prefix heads | Qwen five domains | All five domains independently accepted | [Experiment](previous_state_conditioned_seed43_20261130/README.md), [results](previous_state_conditioned_seed43_20261130/result/RESULTS.md) |
| previous_state_current_step_seed43_20261130 | Previous-state branches read [c;e] | Qwen Logic, Fact | Independently CPU accepted | [Experiment](previous_state_current_step_seed43_20261130/README.md), [results](previous_state_current_step_seed43_20261130/result/RESULTS.md) |
| step_and_prefix_conditioned_seed43_20261130 | Step and Prefix state-conditioned branches | Qwen Factuality, Logic | Complete independently accepted | [Experiment](step_and_prefix_conditioned_seed43_20261130/README.md), [results](step_and_prefix_conditioned_seed43_20261130/result/RESULTS.md) |
| previous_state_full_gradient_seed43_20261130 | Full recurrent gradients | Qwen Factuality, Logic | Complete independently accepted | [Experiment](previous_state_full_gradient_seed43_20261130/README.md), [results](previous_state_full_gradient_seed43_20261130/result/RESULTS.md) |
| bounded_memory_relative_step_seed43_20261201 | Bounded max-q Prefix and W=3 relative Step, independent fixed-exponential modifications | Qwen Logic, Fact | Independently CPU accepted | [Results](bounded_memory_relative_step_seed43_20261201/result/RESULTS.md) |
| history_poe_seed43_20261201 | Previous-Prefix history PoE with isolated BCE supervision | Qwen Logic, Fact | Accepted: Logic, Factuality | [Results](history_poe_seed43_20261201/result/RESULTS.md) |
| prefix_history_poe_seed43_20261201 | Prefix-only history PoE; original Step head | Qwen Logic, Fact | Accepted: Logic, Factuality | [Results](prefix_history_poe_seed43_20261201/result/RESULTS.md) |
| prefix_gru_poe_seed43_20261201 | Prefix PoE bias GRU on detached Step alarm sequences | Qwen Logic, Fact | Accepted: Logic, Factuality | [Results](prefix_gru_poe_seed43_20261201/result/RESULTS.md) |
| prefix_adapter_state_seed43_20261202 | Prefix-only adapter with detached previous-state conditioning; original Step pooling | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](prefix_adapter_state_seed43_20261202/result/RESULTS.md) |
| s_g1_poe_seed43_20261202 | Previous-state conditioning with g1-only recurrent PoE, detached q and previous Prefix | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](s_g1_poe_seed43_20261202/result/RESULTS.md) |
| hami_step_previous_state_seed43_20261202 | HaMI token Step with detached previous-state-conditioned Prefix | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](hami_step_previous_state_seed43_20261202/result/RESULTS.md) |
| science_hami_trajectory_batch_seed43_20261204 | HaMI previous-state, contiguous trajectory batches | Qwen Science | Independently accepted; four cards closed | [Results](../../science_hami_trajectory_batch_seed43_20261204/result/README.md) |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 | 85.35 | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) | **79.85** | 85.35 | 91.19 | **93.52** | 90.36 |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | 90.36 |
| Simple Streaming (full recurrent gradients) |  |  | 90.43 |  | 90.10 |
| Simple Streaming (Step + Prefix conditioned) |  |  | 90.81 |  | 90.18 |
| BoundedMaxPrefix |  |  | 89.85 |  | 90.33 |
| RelativeStepW3 |  |  | 90.12 |  | 89.56 |
| Simple Streaming (history PoE) |  |  | 91.20 |  | 89.30 |
| Simple Streaming (Prefix-only history PoE) |  |  | 90.74 |  | 90.19 |
| Simple Streaming (Prefix GRU PoE) |  |  | 90.44 |  | **90.42** |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 91.00 |  | 89.84 |
| Simple Streaming (S + g1-PoE) |  |  | 91.19 |  | 90.19 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | **91.57** |  | 89.60 |
| Simple Streaming (HaMI Step + previous-state conditioned; trajectory batches) |  | **86.59** |  |  |  |


## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | 73.98 | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 | **76.35** | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) | 61.61 | 75.82 | 84.88 | 90.49 | 89.77 |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |
| Simple Streaming (full recurrent gradients) |  |  | 84.59 |  | 89.50 |
| Simple Streaming (Step + Prefix conditioned) |  |  | 84.83 |  | 89.87 |
| BoundedMaxPrefix |  |  | 83.26 |  | 87.50 |
| RelativeStepW3 |  |  | 84.07 |  | 88.83 |
| Simple Streaming (history PoE) |  |  | 84.38 |  | 88.44 |
| Simple Streaming (Prefix-only history PoE) |  |  | 84.32 |  | 88.53 |
| Simple Streaming (Prefix GRU PoE) |  |  | 84.05 |  | 88.87 |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 81.46 |  | 88.55 |
| Simple Streaming (S + g1-PoE) |  |  | 84.88 |  | 89.81 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | **85.07** |  | **90.08** |
| Simple Streaming (HaMI Step + previous-state conditioned; trajectory batches) |  | 73.74 |  |  |  |


Best baseline includes Streaming and excludes this framework and A2. It is the per-domain/task maximum over accepted baseline results, not one model. Blank cells remain unfinished. [Baseline provenance](../references/baselines_seed43.json); [fixed Simple control](../fixed_exponential_seed43_20261130/README.md). No new execution is authorized by this index.