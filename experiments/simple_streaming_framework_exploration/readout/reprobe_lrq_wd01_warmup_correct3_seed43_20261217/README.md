# ReProbe LRQ + SEL + CMB with correct-step weighting

Test the combined effect of stronger weight decay, warmup, linear decay and correct-step weighting on the shared encoder.

| Configuration | Training |
|---|---|
| WD 1e-2 | Historical linear filter |
| LRQ | Previous shared ReProbe encoder with separate learning rates and epochs |
| Correct3 | Same encoder and selection, new schedule and loss |

| Parameter | Setting |
|---|---|
| Frozen layers | Logic 48, Fact 47, Science 47 |
| Seeds | Split 43, training 42 |
| Optimizer | Adam, weight decay 0.1 |
| Peak LR | Encoder and Step 0.0003, events 0.001 |
| Schedule | 5% linear warmup then linear decay across the planned updates for 100 epochs |
| Batch | Complete trajectories to at least 256 positions, final remainder allowed |
| Loss | Step BCE weighted 3 for correct steps and 1 for errors, plus unweighted Prefix BCE |
| Selection | Separate Step and Prefix VAL epochs by AUROC, AP, lower BCE. Patience 10 for both |

Use ordered retained_original_step_ids on all splits. Frozen token features preserve original context. Labels serve as targets only. Keep Step detached in the filter. Combine saved VAL logits from the two selected checkpoints. Evaluate frozen TEST once with each branch using its own selected encoder. Metrics are unweighted. Verify saved predictions. Additional model replay waived.

Status: [Verified results](result/RESULTS.md) for Logic, Factuality.
