# Qwen self-attention with mean pooling

Test whether within-step token interactions alone can replace the original exponential pooling.

| Configuration | Token interaction | Readout |
|---|---|---|
| SelfAttnMean64 | One bidirectional head per step, 64D Q/K/V, scale 1/8 | Mean of valid query outputs, bias-free projection to 5120, three linear logits |

The shared output projection uses standard linear initialization. No residual, FFN, normalization, dropout or exponential weighting. Both losses train attention.

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Adam LR / weight decay | 0.001 / 0.01 |
| Batch | Whole shuffled trajectories, target 256 retained steps |
| Loss | Step BCE + Prefix BCE, detached Step probability in recurrence |
| Epoch limit / patience | 100 / 10 |

Use ordered retained_original_step_ids on every split. Frozen token features follow original text. Labels are targets only. Reset history per trajectory. Select a common epoch by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once on the previously inspected split. Independent replay waived by instruction.

Status [Verified results](result/RESULTS.md) for Logic, Factuality.
