# Intra-step and inter-step attention for the error-state filter

Does weighting later tokens after Step self-attention improve ranking relative to uniform pooling? Event pooling stays uniform.

| Configuration | Step | Events |
|---|---|---|
| IntraInterExp3 | Within-step self-attention and fixed exponential pooling (0 to 3) | Current queries, keys and values from all strictly earlier retained steps, residual and FFN, current mean, independent correction and re-entry MLPs |

| Training parameter | Value |
|---|---|
| Qwen fixed common layer | Logic 48, Fact 47 |
| Split / training seeds | 43 / 42 |
| Initialization | Independent random encoders, 512 channels, 16 heads, one layer, FFN 2048, dropout 0.1 |
| Adam | Encoders and Step MLP 0.0003, event MLPs 0.001, WD 0.01 |
| Loss | Mean Step BCE + mean Prefix BCE, detached Step in both state updates |
| Batch | Complete shuffled trajectories to at least 256 positions, retain remainder |
| Epoch cap / patience | 100 / 10 for both tasks |

Use ordered retained_original_step_ids before detection on every split. Original generator context stays frozen. Labels are targets only. No prompt in the attention bank. First step has no history and Prefix equals Step. Select Step and Prefix epochs separately by VAL AUROC, AP and lower BCE. Combine selected Step logits and selected transition logits before the original recurrence. Frozen TEST once per domain, saved-score verification only. Extra replay waived by user.

Status: Logic, Factuality verified. [Results](result/RESULTS.md)
