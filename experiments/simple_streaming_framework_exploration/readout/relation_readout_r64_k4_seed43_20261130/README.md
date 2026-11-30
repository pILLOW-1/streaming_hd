# Simple Streaming: relation readout (r64, k4)

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Factuality, Logic. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.

## Motivation

Test whether querying relevant historical Step summaries helps distinguish unresolved errors from recovery. A fixed recursive summary may dilute relevant earlier premises or corrections. This is a hypothesis, not an established mechanism. Added capacity and changed aggregation are not separately isolated.

| Configuration | Conditional branch inputs | History | Gate |
|---|---|---|---|
| Previous-state conditioned, accepted control | c_t | Original fixed exponential Prefix | Detached own previous Prefix probability |
| Relation readout r64 k4 | [e_t;m_t] | Learned causal top4 attention over original e_i | Identical gate |

s_ti=(Wq e_t)^T(Wk e_i)/sqrt(64), strictly i<t within the same original trajectory. Select min(4,t-1) highest scores, softmax only over selected valid entries, and m_t=sum alpha_ti e_i. m_1=0. No normalization, value projection, gold history, future context, or additional loss. q and the N/U/R mixture remain unchanged. Query/key projections and both conditional heads train jointly. Top-k indices are discrete; gradients pass through selected scores. Use every original step, including label-masked positions, for history and own-state propagation.

## Training parameters

| Parameter | Setting |
|---|---|
| Backbone / labels | Frozen Qwen3.8-27B; corrected whole-family random6:2:2 seed43 |
| Candidates | Independent layers1-64 per domain;128 fits total |
| Retrieval | r=64, k=4 fixed before training; bias-free Wq/Wk; values are original Step exponential pools |
| Initialization | Seed42 matched Step head; original conditional weights on memory columns, current e columns zero; identical untied branches; fresh random query/key |
| Parameters | 680963; accepted control15363 |
| Optimizer | Adam lr0.001, weight decay0.0001; no scheduler |
| Batch / epochs | 256 shuffled supervised positions; max100, patience10 |
| State | Current-parameter own Prefix rollout before each update; previous probability detached; reset per original trajectory |
| Selection | Joint mean VAL AUROC, then mean AP, then lower mean marginal BCE |
| Threshold / TEST | Own VAL F1 thresholds; selected frozen TEST once per domain; validation from saved predictions |
| Resources | Four4090 (two additional cards directly approved to protect the deadline) with existing feature volume; measured safe concurrent independent fits, automatic refill and full-state resume |

Control results are reused without refitting or replay. r and k are not selected on TEST. No additional all-history or hyperparameter-search arm is authorized.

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

Missing metrics stay empty. Tables are synchronized with current published references when verified results become available. No motivation-document adoption.

## Outcome and limits

Logic selects layer36 epoch10: Step91.55%, Prefix81.98%. Fact selects layer50 epoch6: Step90.08%, Prefix89.66%. Relative to the previous-state-conditioned control, Step/Prefix changes are +0.36/-2.90pp in Logic and -0.28/-0.11pp in Fact. Prefix A_post is55.74% in Logic (-0.27pp) and70.41% in Fact (+0.08pp), using the original fixed-positive-pool history masks. These masks are unchanged; retrieval itself reads all original historical steps, including masked ones.

This two-domain, single-seed experiment does not show an overall Prefix AUROC gain. It does not establish that historical relations are absent or intrinsically harmful. Retrieval, branch inputs and added capacity are not separately isolated. Step uses the unchanged head/objective but the jointly selected layer/epoch differs, so its metric changes do not demonstrate improved Step learning. r64/k4 were fixed before training; no TEST tuning, additional control fit or model replay occurred. No unified motivation adoption.

All128 candidate epoch histories, saved VAL IDs/labels/checkpoint hashes, global VAL ranking, own VAL thresholds and the two once-only frozen TEST prediction files passed independent CPU checks. Source synthetic gates verified causal/trajectory isolation, empty-history memory, selected-score gradients, detached own-state recurrence and equivalence of linear aggregation. Learned query/key projections and branch weights are refreshed at each optimizer update; no stale epoch-level gates. The experiment adds680963 parameters in total versus15363 in the control.

Four distinct4090 GPUs were used after direct approval to add two cards; each ran resource-admitted independent layer fits with automatic refill. One empty container that did not start was replaced before owning any fit. Final candidate ownership and epoch-history checks found no duplicate or missing fit. Ancillary source manifests are refreshed for final publication; the executed scientific worker remained unchanged after its model gate.
