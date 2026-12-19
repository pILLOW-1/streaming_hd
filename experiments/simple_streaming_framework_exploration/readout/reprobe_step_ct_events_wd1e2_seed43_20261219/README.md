# Qwen ReProbe Step and prefix-context events

Test whether local token interactions for new errors complement longer context for correction and re-entry.

| Configuration | Step | Correction and re-entry |
|---|---|---|
| ReProbeCT | Target-marked MLP projection, one 16-head Transformer, masked mean, MLP | Independent linear heads on the inclusive prefix token mean with exponential decay 0.003 |

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Adam LR / weight decay | 0.001 / 0.01 |
| Batch | Whole trajectories, target 256 retained steps |
| Loss | Step BCE + Prefix BCE, detached Step probability in recurrence |
| Epoch limit / patience | 100 / 10 |

Use ordered retained_original_step_ids on every split. Frozen token features follow original text. Labels are targets only. Reset history per trajectory. Select a common epoch by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once. Independent replay waived by instruction.

Status [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
