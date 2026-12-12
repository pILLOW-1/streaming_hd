# Qwen | Token-level evidence revision

Does comparing a token with earlier values retrieved by content improve correction and re-entry? Each head attends to current value, retrieved value, difference, elementwise product and coverage. Read before writing. Reset both matrices at trajectory boundaries.

| Configuration | Update |
|---|---|
| Reference | Archived current-step WD 0.01 filter |
| Revision | Two 32 by 32 memories, uniform token writes summing to one per step, zero initial output residual |

| Parameter | Setting |
|---|---|
| Inputs | Frozen original-text features. Only ordered retained_original_step_ids in detector history. Labels only as targets |
| Depth | Previously selected WD depth, Logic and Multi-hop 48, Science, Fact and Math 47 |
| Seeds | Split 43, training 42. Independent detector per domain |
| Training | Adam 0.001, weight decay 0.01, shuffled full trajectories to at least 256 steps |
| Loss | Step and Prefix BCE with detached Step in recurrence. Add 0.1 times each event BCE averaged on eligible steps, empty sets contribute zero |
| Event targets | On Step negatives predict correction after positive Prefix, re-entry after recovered history |
| Selection | Up to 100 epochs, patience 10. Mean VAL AUROC, then mean AP and lower BCE |

Exploratory VAL only. No TEST. Logic, Fact and Science verified on VAL. Math and Multi-hop pending. [Results](result/RESULTS.md).
