# Cetus Math and Multi-hop extension

Compare stronger Adam weight decay with the accepted current-step-heads filter while preserving its model, retained-step recurrence, inputs and selection rule. This extension adds only Math and Multi-hop; earlier domains retain their accepted results.

| Configuration | Domains | Input and history |
|---|---|---|
| Current-step heads, stop-gradient, trajectory batch; weight decay 1e-2 | Qwen Math, Multi-hop | Original unnormalized FP32 step_exp3; construct history from ordered retained_original_step_ids before detection; preserve original output IDs |

| Training parameter | Setting |
|---|---|
| Split / training RNG | Seed43 / seed42 |
| Candidates |64 independent layers per domain |
| Heads | Three biased current-step linear sigmoid heads;15363 parameters |
| Recurrence | Step probability stopped in both state transitions; Prefix states retain full trajectory gradients; initial states zero |
| Batch | Shuffle complete trajectories with NumPy default_rng42; accumulate at least256 retained positions, allow overflow and keep tail |
| Loss | Original marginal Step BCE plus Prefix BCE |
| Optimizer | Adam, lr0.001, weight decay 0.01 |
| Limit |100 epochs, patience10; independent optimizer/BN/RNG states |
| Selection | Joint own-VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Frozen selected TEST once per domain; saved-prediction IDs, labels, coverage, global selection and metrics independently verified |
| Feature handling | Reuse exact accepted pools, verify original/copy signatures and hashes, retain every original |

Status: Math, Multi-hop independently accepted; both requested domains complete.

| Domain | Step TEST AUROC (%) | Prefix TEST AUROC (%) | Selected layer / epoch |
|---|---:|---:|---:|
| [Math](result/Math.json) | 81.05 | 68.10 | 47 / 6 |
| [Multi-hop](result/Multi-hop.json) | 93.55 | 92.55 | 48 / 20 |

[Parent comparison](../../README.md), [frozen configuration](config.json), [public executable reference](https://github.com/pILLOW-1/streaming_hd/tree/99e07cfec6ab10444a81fd8748b786aaba194ed6/code/ours/error_state_filter_current_step_wd1e2_seed43_20261209). Extra model replay is waived, not marked as a passed replay. Raw inputs, predictions and weights remain private.
