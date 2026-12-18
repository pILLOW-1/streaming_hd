# Error-state filter with prior state revision

Can the current step revise an earlier error assessment before correction and re-entry?

| Configuration | Input | Update |
|---|---|---|
| Revision | Fixed exp(3r) pooling over the current retained step | Normalize (C, U exp(dU), R exp(dR)) from the previous state. Apply the original transition to these revised masses. Initialize (1,0,0) and carry the resulting state forward. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Heads | Linear Step, correction and re-entry. Two zero-initialized linear log weights dU and dR. |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE. Stop Step gradients in the recurrence. |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are targets only. Select by mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Revision | 91.29 | 90.17 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Revision | 83.62 | 88.49 | 74.01 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 6 | [Metrics](result/Logic.json) |
| Factuality | 47 | 9 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |

[Saved score diagnostics](result/diagnostics.json) compare WD and revision outputs at matched positions.
