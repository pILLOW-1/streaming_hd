# Simple Streaming framework exploration

Maintain the Simple Streaming framework and its experiments here as an independent research direction. This directory is not an A2 exploration tree. Existing methods, including A2, are external comparison references when their data and evaluation protocols match.

Executable source stays under `ours/simple_streaming_framework_exploration/`; this directory contains framework definitions, experiment records, indices and verified numeric results. Do not publish raw samples, feature banks or weights.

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
| fixed_exponential_seed43_20261130 | Fixed exponential readouts, linear heads, three-state CE | Qwen Logic, Factuality | Independently CPU accepted; both paid GPUs stopped | [Experiment](fixed_exponential_seed43_20261130/README.md), [results](fixed_exponential_seed43_20261130/result/RESULTS.md), [numeric index](fixed_exponential_seed43_20261130/result/index.json) |

No further experiment is launched or authorized by this index.

## Recording rules

- Give each experiment its own subdirectory before execution. State its motivation, a configuration table, a separate training-parameter table, evaluation protocol and actual completion status.
- Add one motivated design at a time with a matching control. Keep separate changes in separate experiments.
- Pin corrected data/split identity and independent candidate states. Use VAL-only selection and one frozen selected TEST. Compute further diagnostics from saved predictions.
- Report Step and Prefix in separate tables with the same configuration rows and domain columns. Leave unfinished or unauthorized cells empty.
- Reuse compatible accepted reference results without refitting or TEST replay. Distinguish changes in joint checkpoint/layer selection from direct changes in Step optimization.
- Publish each independently verified completed configuration with numeric provenance, a result index and a normal Git commit. Submitted, trained-only and VAL-frozen are not accepted results.
- Update the unified motivation document only after the user adopts a finding. No mechanism claim follows from these initial single-seed results.

## Step TEST AUROC (%)

| Configuration | Logic | Factuality |
|---|---:|---:|
| Simple Streaming: fixed exponential | 90.44 | 90.19 |
| A2 external reference | 87.48 | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Factuality |
|---|---:|---:|
| Simple Streaming: fixed exponential | 84.04 | 89.00 |
| A2 external reference | 83.87 | 90.04 |

Updated labels, whole-question-family random6:2:2 split seed43 and training seed42. Each domain independently searches64 layers with joint mean Step/Prefix VAL selection. The experiment records include exact metrics, selected layers, thresholds, hashes, history diagnostics and execution provenance. The framework name is independent of the historical execution identifier retained in numeric provenance.
