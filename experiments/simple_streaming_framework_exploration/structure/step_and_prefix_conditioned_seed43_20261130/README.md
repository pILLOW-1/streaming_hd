# Simple Streaming (Step + Prefix conditioned)

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.

## Motivation

Distinguish new Step errors from inherited content by allowing Step heads to specialize under predicted previous erroneous versus clean states. This is an independent change from the accepted previous-state-conditioned control; it is not combined with the other new arm or any relation readout.

| Configuration | Step | Prefix | Previous state | Parameters |
|---|---|---|---|---:|
| Accepted previous-state control | Single linear head on e | Two linear heads on c | Detached own previous Prefix probability |15363|
| Simple Streaming (Step + Prefix conditioned) | Two copied linear heads on e, probability mixture | Same two heads on c | Detached own previous probability for both mixtures |20484|

Only add a second Step head and mix both by detached own previous Prefix probability; Prefix remains unchanged.

## Training parameters

| Parameter | Setting |
|---|---|
| Backbone / labels | Frozen Qwen3.8-27B; corrected whole-family random6:2:2 split43 |
| Candidates |64 independent layers per domain;128 fits per configuration|
| Inputs | Identical fixed exponential e/c pools, every original step including masked steps |
| Initialization | Seed42 matched original Step/Prefix weights and biases; extra head is a copy, not a trained checkpoint |
| Optimizer | Adam lr0.001, weight_decay0.0001; no scheduler or new clipping |
| Batch / epochs |256 shuffled supervised positions; max100 epochs, patience10; unchanged weighting|
| Recurrence | Current-parameter own-state rollout before every update; first state0, reset only at trajectory boundary; no gold history or threshold gate|
| Selection | Joint mean VAL AUROC, then mean AP, then lower mean marginal BCE |
| TEST | Own VAL F1 thresholds; selected frozen TEST once/domain; further checks from saved predictions |
| Scheduling | Both new arms share one resource-admitted disjoint layer queue per existing card after current task; automatic refill/full-state resume |

q_t = h_t sigmoid(u1^T e_t+d1)+(1-h_t)sigmoid(u0^T e_t+d0), h_t=stopgrad(pi_prev). Prefix r_t uses the same h_t and its original two c heads. pi_t=q_t+(1-q_t)r_t. Both Step copies start equal, so the initial function matches the control; no gradient is passed through the recurrence.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | **91.19** | **93.52** | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |
| Simple Streaming (full recurrent gradients) |  |  | 90.43 |  | 90.10 |
| Simple Streaming (Step + Prefix conditioned) |  |  | 90.81 |  | 90.18 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** | 90.49 | 89.77 |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |
| Simple Streaming (full recurrent gradients) |  |  | 84.59 |  | 89.50 |
| Simple Streaming (Step + Prefix conditioned) |  |  | 84.83 |  | **89.87** |

Missing cells remain empty. Main framework tables remain fixed-exponential only. No new mechanism or motivation-document adoption.