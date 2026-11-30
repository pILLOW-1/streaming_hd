# Simple Streaming: Prefix + relation memory (r16, k4)

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.

## Motivation

Keep the existing causal Prefix summary c_t and add retrieved historical Step summaries m_t. Test whether the relation memory complements c rather than replacing it. Rank16 and top4 are fixed inputs, not TEST-selected values. The prior [e;m], r64 configuration also changes the direct branch input, projection rank and initialization placement; that comparison cannot isolate those factors.

| Configuration | Branch inputs | Retrieval | Gate |
|---|---|---|---|
| Accepted previous-state control | c_t | None | Detached own previous Prefix probability |
| Prefix + relation memory r16 k4 | [c_t;m_t] | Current e_t queries strict historical e_i, rank16, top4 | Same gate |

s_ti=(Wq e_t)^T(Wk e_i)/sqrt(16), i<t within each original trajectory; softmax over up to4 selected valid histories, m=sum alpha e_i, m_1=0. No value projection, normalization, extra loss or future/gold state. Every original step, including masked steps, is retained for retrieval and state propagation. Both conditional branches read [c;m]. Step q, r=stopgrad(pi_prev)*g1+(1-stopgrad(pi_prev))*g0 and N/U/R CE stay unchanged.

## Training parameters

| Parameter | Setting |
|---|---|
| Model / labels | Frozen Qwen3.8-27B; corrected whole-family random6:2:2 split43 |
| Candidates | Independent layers1-64/domain;128 fits |
| Retrieval | r16, k4, learned bias-free query/key; unprojected e_i values |
| Initialization | Seed42 matched Step and c coefficients; memory coefficients zero; identical untied branches; fresh query/key. Initial function matches accepted control |
| Parameters | 189443 total; control15363 |
| Optimizer | Adam lr0.001, weight_decay0.0001; no scheduler |
| Batch / budget | 256 shuffled supervised positions; max100 epochs/patience10 |
| State | Current-parameter own-state rollout before every update; previous gate detached; trajectory resets |
| Selection | Joint mean VAL AUROC, then mean AP, then lower mean marginal BCE |
| Threshold / TEST | Own VAL F1 thresholds; selected frozen TEST once/domain; subsequent checks use saved predictions |
| Resources | Original feature volume, disjoint layer ownership, measured resource admission and automatic refill |

Zero memory coefficients match the control at initialization. Task-loss gradients reach query/key once memory coefficients become nonzero; normal Adam weight decay still applies throughout; this is expected, not frozen retrieval. Synthetic checks separately test initial equivalence and nonzero finite gradients after a memory coefficient perturbation. No control refit or extra model replay. Missing domain cells stay empty.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 | **93.52** | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |
| Simple Streaming (relation readout r64 k4) |  |  | **91.55** |  | 90.08 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 89.54 |  | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** | 90.49 | **89.77** |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |
| Simple Streaming (relation readout r64 k4) |  |  | 81.98 |  | 89.66 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 80.89 |  | 88.77 |

Main framework tables stop at fixed exponential; this experiment is maintained only in readout. No new motivation-document adoption.

## Outcome and limits

Logic: layer49 epoch13; Step 89.54%, Prefix 80.89%. Relative to previous-state control, Step/Prefix changes are -1.65/-4.00pp. Prefix A_pre/A_post changes are -4.02/-3.91pp.
Factuality: layer47 epoch3; Step 90.19%, Prefix 88.77%. Relative to previous-state control, Step/Prefix changes are -0.17/-1.00pp. Prefix A_pre/A_post changes are -1.23/-0.05pp.

These are descriptive single-seed results. Joint selection changes the selected Step layer/epoch; do not attribute Step metric changes to changed Step learning. Comparison with [e;m],r64 also changes the direct branch input, retrieval rank and initialization placement, so these factors are not separately identified. No new mechanism, dead-end decision or unified motivation adoption follows.

All128 candidate epoch histories, saved VAL IDs/labels/checkpoint hashes, AUROC/AP/BCE, global VAL selection, thresholds and the two once-only frozen TEST files passed independent CPU checks. Further model replay remains waived by direct human instruction; no replay was performed.
