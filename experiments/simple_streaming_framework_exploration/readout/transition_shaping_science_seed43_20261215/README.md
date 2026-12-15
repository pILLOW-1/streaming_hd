# Transition representation shaping on Qwen Science
Can cross-trajectory supervision separate correction from continued error and re-entry from continued recovery?

| Arm | Input and supervision |
|---|---|
| E0 | Current pool, conditional event BCE |
| E1 | Adjacent difference, conditional event BCE |
| E2 | Unit 64-dimensional projected difference, conditional event BCE |
| E3 | E2 plus supervised contrast across trajectories within each risk set |
| E4ctrl | Current pool plus E2 for event logits, Step and Prefix BCE |
| E4 | E4ctrl plus E3 contrast, Step stop-gradient in recurrence |

| Parameter | Setting |
|---|---|
| Data | Qwen Science layer 47, split 43, seed 42. TRAIN and VAL only |
| History | Ordered retained_original_step_ids only. Original frozen generator text. Zero difference at trajectory start. Labels only as targets and loss masks |
| Optimizer | Adam 0.001, decay 0.01, at most 100 epochs, patience 10 |
| Batches | Whole trajectories until 256 steps. Auxiliary pairs sampled from TRAIN only. Temperature 0.1, coefficient 0.1 |
| Selection | E0-E3 mean event VAL AUROC. E4 pair joint Step and Prefix validation ranking. No TEST |
| Status | [TRAIN and VAL diagnostic complete](result/README.md). No TEST |
