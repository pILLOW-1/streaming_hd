# Cetus Math and Multi-hop: current-step event heads

Test whether three linear readouts of the current frozen Step representation can replace history similarity and temperature parameters. This extension preserves the frozen marginal objective and evaluates two independent Qwen domains; it does not enter the original baseline or HaMI completion counts.

| Configuration | Forward model | Objective |
|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | Three biased linear heads q, rho, eta read only current e; detached q in both updates; gradients through both probability states across the retained trajectory | Mean Step BCE + mean Prefix BCE; no auxiliary losses |

| Training parameter | Setting |
|---|---|
| Candidate layers | 1–64 independently initialized per domain |
| Split / initialization | Corrected Qwen seed43 / training seed42 |
| Features | Original FP32 exponential Step pools; retained original IDs selected before detector recurrence |
| State | Start p=omega=0 at each trajectory; no similarity, alpha, beta or temperature |
| Batch | NumPy default_rng42 epoch shuffle; complete trajectories until at least256 retained positions; overflow and tail retained |
| Optimization | Adam lr0.001, weight decay0.0001, max100epochs, patience10 |
| Selection | Joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Freeze selected checkpoint, TEST once/domain; independently check saved predictions, IDs, labels and coverage |
| Execution | One continuous PBS owner/domain, independent layer states with measured safe refill |

**Status:** COMPLETE_INDEPENDENTLY_ACCEPTED. Each completed domain is independently checked from saved predictions.

All raw and pooled originals remain on their producer nodes. Copies are verified against their accepted byte identities. Previously full-hashed copies with unchanged object signatures are reused without redundant full-file hashing; every transferred stream receives a complete destination SHA check. Retained-only input construction and read-only mmap page release are tested separately from the unchanged portable scientific kernels. No generator extraction or previous-method fit is repeated.

The historical control advanced on all original intermediate steps. Comparison therefore includes the retained-history policy change, not just removal of similarity. Control correction scores are reused only if stored in the selected VAL archive, otherwise reported unavailable without replay.
