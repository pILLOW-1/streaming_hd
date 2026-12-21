# Joint filter with shared ReProbe features
Test whether the ReProbe projection and optimization recipe improve a shared encoder for new errors, correction and re-entry.

| Configuration | Token encoder | Readout |
|---|---|---|
| SharedAdamW | 5120 to 1024 to 512 MLP with LayerNorm and GELU, target embedding, one 16-head Transformer with FFN 2048 | Masked mean, three independent linear heads |

| Training parameter | Value |
|---|---|
| Qwen layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seed | 43 / 42 |
| Fused AdamW | Peak LR 0.0005, WD 0.1 except bias and 1D parameters |
| Schedule | 5 epochs, 5% warmup then linear decay, global clip 1 |
| Dropout | 0.1 |
| Batch | Complete shuffled trajectories until at least 128 retained steps, allow final remainder |
| Loss | Unweighted Step BCE plus unweighted Prefix BCE |

All parameters trained from scratch together. Only the Step probability is detached in recurrence. Prefix gradients reach the shared encoder via both event heads. All real tokens in the current step receive the target marker. Sort by length for encoding only and restore trajectory order before filtering.

Use ordered retained_original_step_ids on all splits. Frozen features follow original text. Preserve original IDs. Labels only serve as targets and evaluation strata. Joint VAL selection by mean AUROC, AP and lower BCE. One frozen TEST per domain. Independent replay waived by user.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
