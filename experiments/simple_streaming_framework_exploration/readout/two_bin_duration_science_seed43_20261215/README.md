# Two age bins in the Qwen Science error-state filter
Measure how much of the privileged duration gain survives coarse binning and online prediction.

| Arm | Event features |
|---|---|
| E0 | Current step |
| E1 | Add gold prior U and R indicators |
| E2 | Add log(1 + min(age, 2)) for each prior gold state |
| E3 | Add predicted expected binned log ages for U and R |
| E4 | Add full log(1 + age) from prior gold states |

| Training parameter | Value |
|---|---|
| Layer | Science 47, step Exp-3 |
| History | Ordered retained_original_step_ids. Original frozen generator. Only E1, E2 and E4 use previous gold Prefix labels on TRAIN and VAL. No TEST. |
| Loss | Step and Prefix BCE. Step detached in recurrence. |
| Adam | Learning rate 0.001, decay 0.01, split 43, seed 42 |
| Batch | Whole trajectories to at least 256 positions |
| Evaluation | Epochs 3, 25, 50, 100 and best joint VAL mean AUROC, AP, then lower BCE per arm over 100 epochs |
| Status | [Complete, VAL only](result/README.md) |
