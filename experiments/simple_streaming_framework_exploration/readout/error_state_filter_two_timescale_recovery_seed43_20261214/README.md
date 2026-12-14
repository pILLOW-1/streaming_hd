# Two timescales for recovery

Does separating transient and stable recovery improve discrimination after the first error beyond slowing re-entry alone? Compare E2 to E1 first. Retain the original Step and correction heads. A fraction alpha of each correction enters a slow state with 0.05 times the re-entry rate. The rest enters the ordinary recovered state. Both channels feed the same unresolved state.

| Configuration | Slow fraction |
|---|---|
| E0 WD 0.01 | 0, archived |
| E1 | 1 |
| E2 | 0.5 |
| E3 | Learned sigmoid, initialized at 0.5 |

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, 64 layers each |
| History | Only ordered retained_original_step_ids in each split. Frozen generator uses original text. Labels are targets only |
| Features | Fixed step exponential pooling, exponent 3 |
| Loss | Step BCE + Prefix BCE, Step detached in recurrence |
| Adam | lr 0.001, decay 0.01, training seed 42, split 43 |
| Batch | Complete shuffled trajectories until at least 256 retained positions |
| Epochs | Up to 100, patience 10 |
| Selection | Separate joint VAL mean AUROC, mean AP, lower marginal BCE per domain and arm |
| Evaluation | One frozen TEST per detector. Verify saved scores, original IDs and coverage. Additional replay waived by user |

**Status** 6/9 independently verified. [Results](result/RESULTS.md)
