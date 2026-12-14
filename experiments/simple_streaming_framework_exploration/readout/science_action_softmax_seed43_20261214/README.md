# Science · Explicit state retention
Can competing actions improve post-error discrimination without suppressing real changes?

| Arm | Transition rates |
|---|---|
| WD | Original independent sigmoid heads |
| slow05 | Fixed 0.05 multipliers |
| softmax | Keep, repair and re-entry share one softmax |
| softmax_ce | Same with unit-weight action CE |

| Parameter | Setting |
|---|---|
| Scope | Qwen Science layer 47, split 43, seed 42. TRAIN and VAL only |
| Features | Original exponential pooling. Ordered retained_original_step_ids only, frozen generator sees original text |
| Step | Original saved WD probabilities fixed, no gradient through q |
| Event training | Adam 0.001, decay 0.01, whole trajectories to at least 256 positions |
| Objective | Marginal Step and Prefix BCE. Optional action CE averaged over past-error steps with current Step negative. Labels only form targets and loss masks |
| Selection | Up to 100 epochs, patience 10. Joint VAL AUROC, then AP, then lower BCE |
| Status | [VAL diagnostic complete](result/README.md). No TEST. |

