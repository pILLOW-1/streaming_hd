> Cancelled by direct human instruction. The frozen handoff is historical context; no new preparation, source extraction, submission or fitting is authorized for this extension. Other original Cetus tasks continue.

> Cancelled by direct human instruction. The frozen handoff is historical context; no new preparation, source extraction, submission or fitting is authorized for this extension. Other original Cetus tasks continue.

# Qwen Multi-hop: HaMI Step with previous-state-conditioned Prefix

Direct human authorization in the parent chat: "run this scheme on Multi-hop too". This extends only the accepted HaMI Step + previous-state conditioned configuration to Qwen Multi-hop on Cetus. Parent RunPod Logic/Fact is complete and all cards are deleted. No new RunPod, Math/Science method extension, extra models/seeds or TEST replay is authorized.

## Motivation and exact configuration

Test whether token-level HaMI evidence selection combined with state-conditioned inheritance/recovery readout transfers to Multi-hop. This is a descriptive domain extension, not a mechanism claim.

| Configuration | Step | Prefix | Objective | Status |
|---|---|---|---|---|
| HaMIStepPreviousState | Trainable token HaMI scorer, stable top floor(0.1*n)+1 probability mean | Fixed exponential 0.003; cloned g0/g1 linear heads mixed by detached previous own predicted Prefix | Original N/U/R CE only | Cancelled by direct user |

| Parameter | Value |
|---|---|
| Model/data | Frozen canonical Qwen identity/revision; corrected Multi-hop assets/labels_seed43, same whole-question-family split |
| Candidate layers | 1-64, independent parameters/BN/Adam/RNG/epochs/VAL selection |
| Batch | 256 supervised positions, all current-Step tokens of those positions form the original HaMI BN batch |
| Optimizer | Adam, lr0.001, weight_decay0.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Selection | Joint VAL mean Step/Prefix AUROC, mean AP, then lower marginal BCE |
| TEST | Exactly one selected frozen evaluation; saved-prediction ID/label/coverage/metric checks, no independent replay |
| Scheduler | One continuous PBS entry for the entire domain/configuration; measured safe layer workers with automatic refill and full-state resumes |

Token scorer: Linear5120->256, BatchNorm1d256, ReLU, Dropout0.3, Linear256->1. Step q is the mean sigmoid score of stable top floor(0.1*n)+1 tokens. Preserve stable log-mean sigmoid/complement, not mean logits. Both Prefix branches read the original raw fixed-exponential Prefix representation c_t (coefficient0.003). g0 and g1 clone the same Prefix initialization. Let gate=stopgrad(previous own predicted Prefix), first gate0; r=gate*g1+(1-gate)*g0; Prefix=q+(1-q)*r. N/U/R probabilities are q, (1-q)*r, (1-q)*(1-r). No true historical labels in forward. No adapter, learned pooling, GRU/PoE, MIL loss, recovery loss or auxiliary loss.

Before each optimizer update recompute detached gates with current weights, only for the required trajectories and their complete causal original-step prefixes. Historical HaMI scoring uses eval-mode BN/dropout (no BN updates, no dropout RNG draws); the current supervised token batch uses normal training BN/dropout. Do not cache gates across optimizer updates or substitute true Prefix labels. Preserve all original steps, including unsupervised gaps; retained Prefix readouts must match the original native FP32 values. Reconstruct any necessary intermediate original Prefix endpoints only from verified raw sources with the same pooling function. Inference is causal eval-mode with own predictions.

The accompanying worker_reference.py is a RunPod feature/path adapter plus the accepted training loop. Port only the input/environment adapter to established Cetus identities. reader_v2.py freezes the model mathematics. Original numerical gate compares width8/5120 forward and all parameter gradients; reader_host.py/worker_host_reference.py optionally show a bitwise-validated CPU-buffer placement. Memory mapping/chunked eval input staging is allowed when numerically equivalent. Training BN membership must remain the full original selected current-token batch: arbitrary token microbatch BN is not equivalent. Source buffering may be bounded; immutable features are not removed.

Accepted Logic/Fact and control cells below are parent reference results; Multi-hop remains empty until independently accepted.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 |  | 90.36 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 90.63 |  | 89.63 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | 91.57 |  | 89.60 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | 84.88 |  | 89.77 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 84.15 |  | 89.14 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | 85.07 |  | 90.08 |
