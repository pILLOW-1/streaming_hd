# Qwen error-state filter with gated attention pooling

Test whether content-selected tokens improve the current-step readout while retaining a mean residual. No GRU or extra history retrieval.

| Configuration | Encoder | Outputs |
|---|---|---|
| GatedPool128 | Projected step mean queries four 32-dimensional key/value heads, scalar gated residual, dropout 0.1 and LayerNorm | Three linear heads, stopped Step probability in both original state updates |

| Training parameter | Setting |
|---|---|
| Qwen layers | Logic 48, Fact 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Batch | Complete shuffled trajectories to 256 retained steps with overflow |
| Adam | LR 0.001, WD 0.01, 100 epochs maximum, patience 10 |
| Loss | Step BCE + Prefix BCE, shared encoder trained by both |

Use ordered retained_original_step_ids in every split. Original frozen token features retain their original context. Labels are targets only. Keep original position IDs. Select each domain independently by mean Step and Prefix VAL AUROC, AP, then lower BCE. Evaluate TEST once after freezing. Verify saved predictions without model replay (waived).

Status: independently verified on Logic, Factuality. [Verified results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 |  |
| GatedPool128 | 88.168 | 88.910 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 |  |
| GatedPool128 | 83.702 | 89.263 |  |
