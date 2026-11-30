# Simple Streaming: previous state + current-Step input

Status: COMPLETE, independently CPU accepted. Both domains completed64 candidates and one frozen selected TEST; all128 epoch histories, checkpoints, saved VAL/global selection, thresholds and TEST IDs/labels/metrics verified. Both owned GPU instances terminated; original1TB feature volume retained.

## Motivation

Test whether exposing the current Step representation to both conditional Prefix branches helps current-state ranking. The matched control is the accepted previous-state-conditioned detector whose branches only read c. Additional input and parameter count are not separately isolated; no mechanism is established.

| Configuration | Branch inputs | Previous-state gate | Objective |
|---|---|---|---|
| Previous-state conditioned, control | c_t | Detached own previous Prefix probability | Original N/U/R CE |
| Previous state + current-Step input | [c_t;e_t] | Identical gate | Identical CE |

Change only g1_t and g0_t inputs to [c_t;e_t]. Keep q_t=sigmoid(wS^T e_t+bS), r_t=stopgrad(pi_prev)*g1_t+(1-stopgrad(pi_prev))*g0_t, pi_t=q_t+(1-q_t)*r_t; pi_0=0. Step=q; Prefix=pi. Probability-space mixture and no gold-history teacher forcing.

## Training parameters

| Parameter | Setting |
|---|---|
| Model / data | Frozen Qwen3.8-27B; corrected full-family random6:2:2 seed43 |
| Input readouts | Identical raw fixed exponential Step/Prefix FP32 pools from verified BF16 native hidden states |
| Initialization | Seed42; identical control Step head and c weights/bias in each branch; new e weight columns zero; untied branches, fresh Adam |
| Parameters | Control15363; proposed25603; additional10240 |
| Optimizer | Adam lr0.001, weight decay0.0001, no scheduler |
| Batch / budget | Shuffled256 supervised positions, max100 epochs, patience10 |
| Causal rollout | All original steps including masked steps, own predictions, detached gate; current parameter snapshot recalculated before each update; trajectory-only resets |
| Candidates / selection | Layers1-64 independently per domain; joint mean VAL AUROC, then mean AP, then lower mean marginal BCE |
| Threshold / TEST | Each output own VAL F1 threshold; selected frozen joint TEST once/domain; further checks from saved predictions only |
| Scheduling | Two24GB4090, measured resource admission, disjoint layer ownership, automatic refill and full-state resume |

The zero-initialized new columns preserve the control function at initialization, so the experiment introduces the new input during learning without changing its initial predictions. This is a matching implementation choice, not an additional experimental arm. Reuse accepted control results; no control refit or replay. Do not infer a direct Step improvement mechanism from different joint checkpoint/layer selection.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | **91.19** |  | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) |  |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** |  | **89.77** |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |

Unfinished cells remain empty. Baseline snapshots and complete five-domain references will be synchronized from the current canonical report at publication. Exact accepted metrics and diagnostics are in [result/](result/RESULTS.md). No unified motivation update.

## Outcome and limits

Logic selects layer49 epoch3; Fact selects layer47 epoch4. Versus the matched previous-state-conditioned control, Step/Prefix AUROC changes are -0.02/-1.25pp in Logic and0.00/-0.56pp in Fact. Prefix AP increases in Logic while overall Prefix AUROC decreases; do not claim that every metric worsens. These two single-seed outcomes do not support an overall Prefix AUROC gain from this input addition. They do not establish that current-Step information is absent or intrinsically harmful. Added inputs/capacity and joint VAL selection remain confounded. Step head training is unchanged, and selection can change Step results. No additional model replay or control refit occurred.

The shared-volume dispatcher lock race was repaired by recovering dispatchers and adopting healthy fit processes. Independent validation checked every layer has exactly one contiguous epoch history and the correct best epoch/early stop. The scientific worker remained unchanged after its gate.
