# Simple Streaming: fixed exponential readouts

Status: COMPLETE, independently CPU accepted. Qwen Logic and Factuality each completed64 candidate layers and one frozen selected TEST on RunPod. Both paid GPUs stopped. Other domains were not run.

## Motivation and configuration

Evaluate a simple causal streaming detector that separates current Step error probability from conditional Prefix error probability, and jointly models the valid N/U/R states. This is the first recorded configuration of the independent Simple Streaming framework. Existing methods provide external comparisons; their results are reused when protocols match.

| Configuration | Step representation | Prefix representation | Heads | Objective |
|---|---|---|---|---|
| Simple Streaming: fixed exponential | Original raw fixed exponential Step pool | Original raw fixed exponential Prefix pool | Separate linear Step and conditional Prefix heads; no explicit error-memory module | Three-state CE |

    q_t = sigmoid(w_S^T e_t + b_S)
    r_t = sigmoid(w_C^T c_t + b_C)
    p_N = q_t
    p_U = (1-q_t) r_t
    p_R = (1-q_t) (1-r_t)
    L = -log p_target
    Step = q_t
    Prefix = q_t + (1-q_t) r_t.

N=(Y=1,C=1), U=(Y=0,C=1), R=(Y=0,C=0). The conditional r_t is not the final Prefix score. Backbone context and causal Prefix information remain available. The ordered likelihood reuses existing primitives; no architecture-novelty or representation-mechanism conclusion is asserted.

## Training and evaluation

| Parameter | Setting |
|---|---|
| Backbone / features | Frozen Qwen3.8-27B; verified native BF16 source hidden states; original unnormalized FP32 exponential readouts |
| Domains | Logic, Factuality |
| Data | Corrected labels; whole-question-family random6:2:2 seed43 |
| Canonical full split SHA256 | eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2 |
| Equivalent two-domain view SHA256 | 61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac |
| Detector initialization | Independent per layer, seed42; two linear heads,10242 parameters |
| Optimizer | Adam, LR0.001, weight decay0.0001; no scheduler |
| Batch / budget | Shuffled supervised positions256; max100 epochs; patience10 |
| Candidates | Native layers1-64 independently trained per domain |
| Checkpoint / layer selection | Joint mean Step/Prefix VAL AUROC, then mean AP, then lower mean marginal BCE |
| Thresholds | Each output's own VAL F1 threshold |
| TEST | Selected frozen joint model once per domain |
| Validation | Independent CPU saved-prediction ID/label/coverage/hash, all candidate VAL metrics and selection, thresholds and TEST metrics; no additional inference |
| Scheduling | Two24GB4090 cards; measured-resource layer admission, disjoint claims, automatic per-slot refill and full-state checkpoints |

## Step TEST AUROC (%)

| Configuration | Logic | Factuality |
|---|---:|---:|
| Simple Streaming: fixed exponential | 90.44 | 90.19 |
| A2 external reference, reused | 87.48 | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Factuality |
|---|---:|---:|
| Simple Streaming: fixed exponential | 84.04 | 89.00 |
| A2 external reference, reused | 83.87 | 90.04 |

[Exact results and diagnostics](result/RESULTS.md), [numeric index](result/index.json).

## Provenance and limits

The user named this independent direction Simple Streaming after execution. The immutable execution receipt retains the earlier internal identifier; this naming change does not change the computation, data or accepted results. The executable source is maintained separately under `ours/simple_streaming_framework_exploration/fixed_exponential_seed43_20261130/`.

The original disk-based feature loader was used for all128 candidate fits. A no-disk retained-pool loader was checked bitwise on six native TRAIN trajectories and used for selected TEST input preparation. Both use the same pooling functions and feature values. A reclaimable-file-cache admission stall was corrected without stopping a fit. Source versions and hashes are retained.

Single-seed point estimates and independent joint VAL selection limit interpretation. Step differences can arise through checkpoint/layer selection; they do not prove a direct change in Step optimization or a representation mechanism. No unified motivation document was changed.
