# Qwen isolated ReProbe with target marking

Measure the combined effect of the official claim projection, target embedding and higher Step head learning rate under gradient isolation. Every valid token belongs to the current step, so the marker is a common learned offset. Padding is masked.

| Configuration | Projection | Marker | Step head LR |
|---|---|---|---|
| Isolated LRQ (previous) | Linear | None | 0.0003 |
| Target MLP | 5120 to 1024 to 512 with LayerNorm and GELU after both layers and dropout 0.1 after the first activation | Binary target embedding | 0.001 |

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Adam learning rates | 0.0003 projection, marker and encoder, 0.001 all heads |
| Transformer | One bidirectional layer, 16 heads, FFN 2048 |
| Weight decay | 0.01 |
| Batch | Whole trajectories, target 256 retained steps |
| Epoch limit / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen token features follow original text. Labels are targets only. Stop gradients through Step probability in the recurrence and at both event head inputs. Select Step and Prefix epochs independently by VAL AUROC, AP and lower BCE. Combine their logits using their respective encoders. Evaluate frozen TEST once. Independent replay waived by instruction.

Status [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
