# Oracle duration on Qwen
Measure the incremental value of elapsed time beyond knowing the previous state. Privileged TRAIN and VAL diagnostic only.

| Arm | Correction | Re-entry |
|---|---|---|
| E0 | Current step | Current step |
| E1 | Add unresolved flag | Add recovered flag |
| E2 | Add log(1 + unresolved age) | Current step |
| E3 | Current step | Add log(1 + recovered age) |
| E4 | Add log(1 + unresolved age) | Add log(1 + recovered age) |

| Training parameter | Value |
|---|---|
| Fixed WD layers | Logic 48, Fact 47, Science 47 |
| History | Ordered retained_original_step_ids. Only earlier gold Prefix labels determine prior run lengths. Recovered requires an earlier positive. Frozen generator features retain original text. |
| Features | Step Exp-3, no standardization. Zero initial age coefficients. |
| Loss | Step and Prefix BCE, detached Step in predicted recurrence |
| Optimizer | Adam 0.001, decay 0.01, seed 42, split 43 |
| Batches | Complete trajectories to at least 256 positions |
| Selection | Up to 100 epochs, patience 10, joint VAL mean AUROC, AP, then lower BCE. No TEST. |
| Status | [VAL diagnostics complete](result/README.md). No TEST. |
