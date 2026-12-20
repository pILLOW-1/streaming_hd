# Feature-wise adaptive Step pooling

Test whether distinct feature channels benefit from selecting different tokens. The two event heads and filter retain the original Exp3 inputs and recurrence.

| Configuration | Values | Weights | Step classifier |
|---|---|---|---|
| FW | Linear 5120 to 512 with bias, GELU | Bias-free linear 512 to 512 and within-step token softmax per channel | Linear 512 to 1 |

| Training parameter | Value |
|---|---|
| Qwen fixed layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Adam learning rate / weight decay | 0.001 / 0.01 |
| Batches | Complete shuffled trajectories until at least 256 positions |
| Loss | Step BCE + Prefix BCE, Step detached in both state updates |
| Epochs / patience | 100 / 10 |

Fit each domain separately from scratch. Select by mean VAL AUROC, then AP and lower BCE. Evaluate frozen weights once on TEST. Independent replay waived by user. Construct each split from ordered retained_original_step_ids before detection. Preserve IDs on predictions and original generator context. Labels are targets only.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
