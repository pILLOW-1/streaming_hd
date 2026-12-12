# Retrospective error-state revision

Does the current step reveal earlier errors and help distinguish correction from persistence? Use one independent detector per domain and configuration. Only ordered retained original IDs contribute. The generator keeps original context. Labels are targets only.

| Configuration | Objective | Outputs |
|---|---|---|
| E0 | Archived current-step filter, WD 0.01 | Step and Prefix, shifted Prefix for comparison |
| E1 | Previous Prefix BCE | Retrospective previous Prefix |
| E2 | Four-way CE on previous and current Prefix | Previous and current Prefix |
| E3 | Six-way CE on previous Prefix, current Step and current Prefix | Three marginals |
| E4 | Six-way CE plus original Step and Prefix BCE | Step marginal and recurrent Prefix |

| Parameter | Value |
|---|---|
| Split and training seeds | 43 and 42 |
| Layers | Logic 48, Fact 47, Science 47 frozen from E0 |
| Representation | Fixed exponential pooling within the current step |
| Batch | Whole trajectories targeting 256 retained steps |
| Optimizer | Adam 0.001, WD 0.01, up to 100 epochs, patience 10 |
| Selection | E1 previous Prefix AUROC excluding starts, E2 current Prefix AUROC, E3 and E4 mean Step and Prefix AUROC. Break ties by AP then lower BCE |
| Scope | VAL diagnosis only. No TEST or additional model replay |

Previous Prefix starts clean. E4 derives correction and re-entry from conditional event probabilities at Step zero given previous Prefix one and zero respectively. The latter pools clean and recovered histories during event training. Only recovered mass can re-enter in the recursion. The Step marginal is detached inside the recurrence. Shared logits also receive event gradients.

All twelve independent VAL fits completed. The selected predictions were verified by retained ID, label and independent AUROC calculations. No TEST inference was performed. [Results](result/RESULTS.md)
