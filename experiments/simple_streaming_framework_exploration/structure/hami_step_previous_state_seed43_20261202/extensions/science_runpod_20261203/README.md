# Qwen Science: HaMI Step + previous-state conditioned

## Motivation
Evaluate the unchanged Logic/Fact configuration on Science using the accepted native reasoning token source and corrected question-family seed43 split. Source acceptance is not a detector result or mechanism conclusion.

| Configuration | Model | Domains | Status |
|---|---|---|---|
| HaMIStepPreviousState | Qwen | Science | Retired at original time cap; 8/64 candidates; no TEST |

| Training parameter | Value |
|---|---|
| Candidate layers | 1–64 independently |
| Step | HaMI5120→256, BN, ReLU, dropout.3, linear1; stable top floor(.1n)+1 probability mean |
| Prefix | Native fixed exponential.003; cloned g0/g1 with own detached preceding Prefix, first0 |
| Loss | Original CE3 only |
| Batch / optimizer | 256 supervised positions; Adam .001; weight decay .0001 |
| Seed / max epochs / patience | 42 /100 /10 |
| Selection | Joint VAL mean AUROC, AP, then lower marginal BCE |
| Evaluation | Selected frozen TEST once; independently validate saved predictions and full states |
| Compute | Four4090, total3.56USD/hour; immediate closeout after acceptance |

All original intermediate steps are preserved. Gates are freshly recomputed before every update with current weights; historical BN/dropout use eval mode, current token-batch training BN membership is unchanged. No true historical labels enter forward. Prefix includes the complete original visible reasoning context, including separators. Scorer buffers contain exactly the original tokens of each Step in their original order. Prefix buffers reside in pinned host memory and are gathered to the GPU; forward, all gradients and BN updates match GPU-buffer reference at widths8/5120. The initial GPU-only Prefix allocation failed before optimizer initialization; no completed fits were lost or reused as results.

## Step AUROC
| Configuration | Logic | Factuality | Science | Math | Multi-hop |
|---|---|---|---|---|---|
| Streaming | | | | | |
| Best baseline | | | | | |
| HaMIStepPreviousState | | | | | |

## Prefix AUROC
| Configuration | Logic | Factuality | Science | Math | Multi-hop |
|---|---|---|---|---|---|
| Streaming | | | | | |
| Best baseline | | | | | |
| HaMIStepPreviousState | | | | | |

Existing control results and completed Logic/Fact results remain in the parent structure tables and are not retrained. Empty cells are unfinished or not duplicated in this execution-specific record. No Science metrics are accepted for this original position-shuffle configuration. The user subsequently changed batch sampling; the independently evaluated [trajectory-batch arm](../../../../../science_hami_trajectory_batch_seed43_20261204/README.md) is recorded separately.

## Verified I/O acceleration

Large history Prefix gathers now copy contiguous pinned-host spans directly to the GPU instead of building an unpinned CPU temporary. A width5120 synthetic check preserved inputs, outputs and linear-head gradients bitwise; transfer-only speedup was21–22x. This is not an end-to-end epoch speedup claim. Existing complete optimizer, BN and RNG checkpoints continue under an exact source-hash migration gate.

Each100GiB container disk holds two verified per-layer slices (about74.4GB), with20GiB safety reserve. Prefetch overlaps training, uses exclusive layer ownership, and automatically refills. Only disposable completed-layer local duplicates are retired; original NAS and Cetus sources are retained. Eight-layer/two-controller synthetic ownership, prefetch and refill gate passed.

Human approved a maximum of3h total (10.68USD), with1h remaining the priority target. The finite cost guard preserves checkpoints and closes the four owned cards at the cap even if incomplete.
