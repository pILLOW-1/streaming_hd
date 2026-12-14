# Science · Inputs to the three-action softmax
Does the reference state help distinguish recovery from continued error?

| Arm | Input |
|---|---|
| WD | Frozen independent rates |
| slow05 | WD rates scaled by 0.05 |
| E0 | Archived current-step softmax |
| E1 | Previous and current pools |
| E2 | Current pool and deviation from the past mean |
| E3 | Current pool, difference and product against the prior Step-probability weighted mean |
| E4 | Same features relative to memory updated after scoring with retention (1-q) times keep probability |

| Parameter | Setting |
|---|---|
| Scope | Qwen Science L47, split 43, training seed 42. TRAIN and VAL only |
| History | Ordered retained_original_step_ids only. Zero initial references, original generator text. Labels are targets only |
| Pool and Step | Fixed exponential and archived frozen WD Step |
| Objective | Step and Prefix BCE, gradient through event rates and E4 memory. No action CE |
| Adam | lr 0.001, decay 0.01. Whole trajectories until at least 256 steps |
| Selection | Max 100 epochs, patience 10. Joint VAL AUROC then AP then lower BCE |
| Status | [VAL diagnostic complete](result/README.md). No TEST. |

