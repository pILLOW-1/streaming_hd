# Qwen dual-readout softmax

Test whether historical evidence can suppress new-error scores while raising unresolved-error scores.

| Configuration | Logits | Outputs |
|---|---|---|
| DualCE | Linear current step, linear prefix, zero | Step A, Prefix A+B |

| Training parameter | Setting |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Split / fit seed | 43 / 42 |
| Pooling | Step exp3, prefix decay 0.003 over retained tokens |
| Loss | Three-class cross-entropy on new, inherited, clean |
| Adam | LR 0.001, WD 0.01 |
| Batch | Whole trajectories, at least 256 positions except last |
| Epochs | At most 100, patience 10 |

All splits use ordered retained_original_step_ids only. Generator features retain the original text context. Labels serve only as targets. Joint VAL selection by mean AUROC, mean AP, then lower mean BCE. One frozen TEST per domain. Verify saved predictions only. Additional model replay waived by user instruction.

Status: independently verified on Logic, Factuality, Science. [Verified results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 |
| DualCE | 91.191 | 88.883 | 86.061 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 |
| DualCE | 84.888 | 89.169 | 76.919 |
