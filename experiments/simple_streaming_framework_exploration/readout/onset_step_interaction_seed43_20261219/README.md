# H3 interaction on Qwen

Test whether a previous change in representation helps separate a new error from an inherited error.

| Arm | Step | Events |
|---|---|---|
| E1 | Current + interaction with previous contrast | Current |
| E3 | Current + interaction with previous contrast | Current, preceding mean, current contrast |

| Setting | Value |
|---|---|
| Fixed depth | Logic 48, Fact 47, Science 47 |
| Split / training seeds | 43 / 42 |
| Readout | Exp-3. Contrast includes its endpoint. EMA rate 0.25. Candidate onsets start at retained step 2. |
| Training | Adam, LR 0.001, WD 0.01, complete shuffled trajectories to at least 256 steps |
| Objective | Step + Prefix BCE. Detach Step in history and transitions. |
| Selection | Joint VAL AUROC, AP, lower BCE. Up to 100 epochs, patience 10. Frozen TEST once per arm. |

Use ordered retained_original_step_ids only on every split. Original generator context and IDs retained. Labels serve only as targets and evaluation strata. No additional model replay per user instruction.

Status: 6/6 verified. Archived WD serves as reference.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| E1 | 91.497 | 89.861 | 86.926 |
| E3 | 91.497 | 89.845 | 86.175 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| E1 | 85.969 | 89.827 | 77.671 |
| E3 | 85.627 | 90.381 | 77.614 |
