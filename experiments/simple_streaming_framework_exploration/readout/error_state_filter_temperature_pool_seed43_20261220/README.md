# Temperature pooling for Step detection

Test whether adapting evidence concentration to the step improves local detection and transfers to Prefix through the unchanged filter. Pool token scores with a normalized weighted log-sum-exp scaled by temperature. Divide scores by temperature before pooling. The adaptive temperature uses a linear readout of the step mean followed by softplus plus 0.0001. All temperatures start at one.

| Arm | Prior | Temperature |
|---|---|---|
| E1 | softmax(3j/n) | Learned scalar |
| E2 | softmax(3j/n) | Adaptive |
| E3 | Uniform | Adaptive |

| Parameter | Value |
|---|---|
| Qwen fixed layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seed | 43 / 42 |
| Adam / weight decay | 0.001 / 0.01 |
| Batch | Whole trajectories until at least 256 positions |
| Event inputs | Fixed Exp3 |
| Loss | Step BCE + Prefix BCE, Step detached in recurrence |
| Epochs / patience | 100 / 10 |

Use ordered retained_original_step_ids before detection in every split. Frozen generator inputs retain the original text context. Labels are targets only. Save original position IDs. Select each arm independently by mean VAL AUROC, then mean AP and lower BCE. Evaluate frozen weights once on TEST. Independent replay waived by user.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
