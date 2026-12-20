# Cross-fitted positional evidence for Qwen Step detection

Test whether correcting for redundant token evidence improves Step and Prefix ranking. Estimate one signed unit-norm vector per domain and arm. Average tokens in eight consecutive bins with floor boundaries. For fewer than eight tokens use adaptive mean pooling.

| Arm | Unnormalized weights |
|---|---|
| E1 | Difference of error and correct class means |
| E2 | Divide each difference by its regularized within-class variance sum |
| E3 | Solve with the full regularized within-class covariance sum |

| Parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / fit seed | 43 / 42 |
| Evidence | Five TRAIN trajectory folds, Exp3 Step linear readout |
| Fold selection | Use 10% of the four fitting folds for internal Step early stopping, then refit on all four |
| Ridge | 0.01 times the mean diagonal of the covariance sum |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories up to or beyond 256 retained steps |
| Training | At most 100 epochs, patience 10, Step and Prefix BCE |
| Event inputs | Original Exp3, detached Step in both state updates |

Each retained position gets eight out-of-fold logits. Fix the resulting weights and refit all three heads from scratch. The readout changes during refitting, so the Fisher solution carries no optimality guarantee for the final model. Choose epochs by mean VAL AUROC, then AP and lower BCE. Evaluate frozen models once on TEST. Independent replay waived by user. Every split uses ordered retained_original_step_ids before detection and preserves original IDs. Generator features retain original text context. Labels serve only as targets.

Logic and Fact used the original code at commit ee7e93d. Science exceeded device memory while preparing bins before its first fold. The rerun used the same card and stored large tensors on local disk with chunked GPU transfers. The statistical protocol is unchanged.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
