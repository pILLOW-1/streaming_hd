# Isolated ReProbe encoder for Qwen

Test whether blocking Prefix gradients into the token encoder preserves Step discrimination.

| Configuration | Encoder training | Event inputs |
|---|---|---|
| Isolated LRQ | Step BCE only | Detached masked mean |

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Adam learning rates | 0.0003 encoder and Step, 0.001 events |
| Weight decay | 0.01 |
| Batch | Whole trajectories, target 256 retained steps |
| Epoch limit / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen token features follow original text. Labels are targets only. Stop Step gradients in the recurrence. Select Step and Prefix epochs independently by VAL AUROC, AP and lower BCE. Combine their logits using their respective encoders. Evaluate frozen TEST once. Independent replay waived by instruction.

Status [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
