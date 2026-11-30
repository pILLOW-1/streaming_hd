# Simple Streaming framework exploration

Maintain the Simple Streaming framework and its experiments here as an independent research direction. External baselines provide comparisons under the same corrected-label seed43 protocol.

Each experiment keeps executable source in its own `code/` subdirectory alongside its definition and verified numeric results. Do not publish raw samples, feature banks or weights.

## Framework

Y denotes a newly introduced Step error; C denotes the current erroneous Prefix state. The three valid states are N=(1,1), U=(0,1), R=(0,0). Given a current Step representation e_t and a causal Prefix representation c_t:

    q_t = sigmoid(w_S^T e_t + b_S)
    r_t = sigmoid(w_C^T c_t + b_C)
    p_N = q_t
    p_U = (1-q_t) r_t
    p_R = (1-q_t) (1-r_t)
    L = -log p_target
    Step score = q_t
    Prefix score = q_t + (1-q_t) r_t.

The first configuration uses fixed exponential Step/Prefix pooling and two linear heads. It has no explicit prediction-weighted error-memory module. The autoregressive backbone and causal Prefix readout retain historical context. The ordered likelihood uses existing mathematical primitives; this record makes no new-architecture novelty claim.

The scientific question is how to distinguish newly introduced errors from inherited errors at Step level, and unresolved from recovered states at Prefix level. This remains open; the first point estimates do not identify a mechanism.

## Experiment index

| ID | Configuration | Domains | Status | Records |
|---|---|---|---|---|
| fixed_exponential_seed43_20261130 | Fixed exponential readouts, linear heads, three-state CE | Qwen five domains | Logic/Factuality/Multi-hop accepted; Math/Science unfinished | [Experiment](fixed_exponential_seed43_20261130/README.md), [results](fixed_exponential_seed43_20261130/result/RESULTS.md), [numeric index](fixed_exponential_seed43_20261130/result/index.json) |
| previous_state_conditioned_seed43_20261130 | Previous predicted Prefix state mixes two conditional Prefix heads | Qwen five domains | Logic/Factuality/Multi-hop accepted; Math/Science unfinished | [Structure exploration](structure/README.md), [results](structure/previous_state_conditioned_seed43_20261130/result/RESULTS.md) |
| relation_readout_r64_k4_seed43_20261130 | Causal Step-summary relation readout r64 k4 | Qwen Factuality | Partial independently CPU accepted | [Experiment](structure/relation_readout_r64_k4_seed43_20261130/README.md), [results](structure/relation_readout_r64_k4_seed43_20261130/result/RESULTS.md) |
| previous_state_current_step_seed43_20261130 | Previous-state branches read [c;e] | Qwen Logic, Fact | Independently CPU accepted | [Experiment](structure/previous_state_current_step_seed43_20261130/README.md), [results](structure/previous_state_current_step_seed43_20261130/result/RESULTS.md) |

Completed configurations are recorded below; further execution requires its own existing or new authorization.

## Recording rules

- Give each experiment its own subdirectory before execution. State its motivation, a configuration table, a separate training-parameter table, evaluation protocol and actual completion status.
- Add one motivated design at a time with a matching control. Keep separate changes in separate experiments.
- Pin corrected data/split identity and independent candidate states. Use VAL-only selection and one frozen selected TEST. Compute further diagnostics from saved predictions.
- Report Step and Prefix in separate tables with the same configuration rows and domain columns. Leave unfinished or unauthorized cells empty.
- Reuse compatible accepted reference results without refitting or TEST replay. Distinguish changes in joint checkpoint/layer selection from direct changes in Step optimization.
- Publish each independently verified completed configuration with numeric provenance, a result index and a normal Git commit. Submitted, trained-only and VAL-frozen are not accepted results.
- Update the unified motivation document only after the user adopts a finding. No mechanism claim follows from these initial single-seed results.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | **91.19** | **93.52** | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |
| Simple Streaming (relation readout r64 k4) |  |  |  |  | 90.08 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) |  |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** | 90.49 | **89.77** |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |
| Simple Streaming (relation readout r64 k4) |  |  |  |  | 89.66 |

Best baseline is the per-column maximum over independently accepted baseline TEST results, including Streaming. It is a descriptive comparison row, not one trained model. Missing cells remain blank; verified fixed-exponential results cover Logic, Factuality and Multi-hop; Math and Science remain unfinished. Bold uses exact values before rounding.

| Best baseline method | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Step | Streaming | SAPLMA | HaMI | Streaming | Streaming |
| Prefix | Streaming | Global Mean | Streaming | Streaming | Global Mean |

[Exact baseline values, methods and provenance](references/baselines_seed43.json).

Updated labels, whole-question-family random6:2:2 split seed43 and training seed42. Each domain independently searches64 layers with joint mean Step/Prefix VAL selection. The experiment records include exact metrics, selected layers, thresholds, hashes, history diagnostics and execution provenance. The framework name is independent of the historical execution identifier retained in numeric provenance.
