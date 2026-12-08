# Cetus Math and Multi-hop: event-supervised error-state filter

Evaluate direct correction and re-entry supervision in the frozen retained-trajectory configuration. These two independent Qwen domains extend the separately managed Logic, Factuality and Science runs. They do not enter the original baseline135 or HaMI Prefix15 completion counts.

| Configuration | Forward model | Supervision |
|---|---|---|
| Stop-gradient error-state filter with event supervision | Three event heads; previous Prefix/history match detached in Step; historical Step weights detached; current Step detached in both transitions; preserve state BPTT and transition-temperature paths | Marginal Step/Prefix BCE plus one mean BCE for each eligible correction/re-entry risk set |

| Training parameter | Setting |
|---|---|
| Candidate layers | 1–64, independent parameters, optimizer and RNG per domain/layer |
| Split / initialization | Corrected Qwen seed43 / training seed42 |
| Input and history | Original unnormalized FP32 exponential Step pools; select ordered retained original IDs before matching or recurrence |
| Batch | NumPy default_rng42 trajectory shuffle; complete trajectories until at least256 retained positions, with overflow and tail |
| Objective | Step BCE + Prefix BCE + correction-risk mean BCE + re-entry-risk mean BCE; empty risk sets zero; auxiliary weights1 each |
| Optimization | Adam lr0.001, weight decay0.0001, max100epochs, patience10 |
| Selection | Joint VAL mean AUROC, mean AP, lower mean marginal BCE |
| TEST | Selected frozen checkpoint once per domain, then independent saved-prediction checks |
| Correction VAL diagnostic | Selected-checkpoint rho AUROC on current Step0 with an observed positive immediately preceding original-step Prefix; truth only supplies diagnostic targets |
| Execution | One continuous independent-layer PBS owner per domain; measured safe refill and complete checkpoint continuation |

**Status:** COMPLETE_INDEPENDENTLY_ACCEPTED. Each completed domain is independently checked from saved predictions.

The historical marginal-only reference used all original intermediate steps. This retained-only configuration changes the history policy as well as the loss; historical results retain their original interpretation. Previous control rho is reported only when it exists in saved VAL predictions. A missing control score is not recomputed or treated as zero.

Original features remain on their producer nodes; temporary transport uses COPY. No backbone forward, RunPod instance, previous-method fit, or additional frozen TEST replay is part of this extension.
