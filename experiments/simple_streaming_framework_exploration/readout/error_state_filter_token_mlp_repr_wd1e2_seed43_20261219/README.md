# Qwen token MLP with fixed exponential pooling

Test whether nonlinear token features improve detection while retaining the original pooling weights.

| Configuration | Token representation | Pool and heads |
|---|---|---|
| TokenMLP | Shared 5120 to 1024 to 512 MLP, LayerNorm and GELU after each linear layer, dropout 0.1 after the first activation | Fixed within-step Exp-3 mean, three linear logits |

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Adam LR / weight decay | 0.001 / 0.01 |
| Batch | Whole shuffled trajectories, target 256 retained steps |
| Loss | Step BCE + Prefix BCE, detached Step probability in recurrence. Both losses train the shared MLP. |
| Epoch limit / patience | 100 / 10 |

Use ordered retained_original_step_ids on every split. Frozen token features follow original text. Labels are targets only. Reset history per trajectory. Select a common epoch by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once on the previously inspected split. Independent replay waived by instruction.

Status [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
