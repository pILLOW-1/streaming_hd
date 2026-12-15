# E1 Cetus: Qwen Math and Multi-hop

Math and Multi-hop are independently accepted after all64 candidates per domain completed. The three original domains remain unchanged in the parent experiment.

| Setting | Value |
|---|---|
| Heads | q: current step exp3; rho/eta: retained-token prefix exp(.003j), including current |
| Recurrence | Both q paths detached; prefix/recovered states preserve cross-step gradients |
| Batch | Whole shuffled trajectories, at least256 retained positions, overflow retained |
| Optimizer | Adam lr0.001, weight decay0.01 |
| Seeds | split43; training42 |
| Candidates |64 independent layers/domain;100epochs, patience10 |
| Selection | Own joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Selected TEST once; independent saved-only acceptance; extra model replay WAIVED |

## TEST AUROC (%)

| Domain | Step | Prefix | Selected layer/epoch | Status |
|---|---:|---:|---|---|
| Math | 79.93 | 65.42 | 35 / 6 | Independently accepted |
| Multi-hop | 93.81 | 92.17 | 48 / 9 | Independently accepted |

The result JSON includes AP, threshold metrics, pre/post decomposition and acceptance checks. Missing values are not substitutes for queued or partially trained candidates.

[Math result](result/Math.json) · [Multi-hop result](result/Multi-hop.json) · [Scientific modules](../../../../../../code/ours/error_state_filter_prefix_events_wd1e2_cetus_math_multihop_seed43_20261215)
