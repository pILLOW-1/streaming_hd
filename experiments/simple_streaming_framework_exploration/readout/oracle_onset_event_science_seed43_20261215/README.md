# Oracle episode onset for event detection

Does the true beginning of the prior Prefix state provide information beyond elapsed time?

| Arm | Feature |
|---|---|
| E0 | Current step, archived predictions |
| E1 | Onset step |
| E2 | Current and onset steps |
| E3 | E2 plus coordinate product |
| E4 | Log of one plus elapsed retained steps |
| E5 | E3 plus E4 |

| Parameter | Setting |
|---|---|
| Scope | Qwen Science layer 47, split 43, training seed 42. TRAIN and VAL only |
| Oracle policy | Explicit exception for this diagnostic. Strictly earlier Prefix labels locate the last state change. Current labels only define targets and risk sets. Ordered retained_original_step_ids. No cross-trajectory history |
| Features | Fixed exponential pooling, exponent 3. No standardization |
| Optimization | Independent linear logits, risk-specific BCE, Adam lr 0.001, decay 0.01. Whole trajectories to 256 steps |
| Selection | Mean event VAL AUROC, patience 10, maximum 100 epochs. No TEST |
| Status | [VAL diagnostic complete](result/README.md). No TEST |
