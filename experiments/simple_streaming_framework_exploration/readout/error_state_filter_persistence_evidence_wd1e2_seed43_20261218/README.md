# Error-state filter with persistence evidence

Test whether evidence of inherited errors can separate new errors from inherited ones and inherited errors from recovery.

| Configuration | Input | Output |
|---|---|---|
| Persistence | Fixed exp(3r) pooling over each retained step | Multiply the inherited mass p-q by exp(d) and normalize the three masses q, (p-q)exp(d), 1-p. Report the first mass for Step and the first two combined for Prefix. Keep the original recurrence. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Original Step and Prefix BCE with detached Step in the filter. Add BCE on normalized inherited mass with target (1-Step)Prefix. Only the zero-initialized linear d head receives this additional gradient. |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are targets only. Select by mean corrected VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Persistence | 91.24 | 89.88 | 86.20 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Persistence | 85.21 | 89.55 | 75.92 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 5 | [Metrics](result/Logic.json) |
| Factuality | 47 | 12 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |

[Saved score diagnostics](result/onset.json) compare WD, raw and corrected outputs at matched positions.
