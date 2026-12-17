# Qwen ReProbe encoder with LRQ, SEL and CMB

Test whether separate optimization rates and checkpoint selection help three nonlinear heads share contextual step features.

| Configuration | Readout |
|---|---|
| WD 1e-2 | Fixed exponential pooling and linear heads |
| LRQ | Shared 512D ReProbe encoder, masked mean and independent 512-512-1 MLPs with dropout 0.1 before GELU |

| Parameter | Setting |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Optimizer | Adam, weight decay 0.01 |
| Encoder and Step LR | 0.0003 |
| Correction and re-entry LR | 0.001 |
| Batch | Whole trajectories until at least 256 retained positions, final remainder allowed |
| Epochs | At most 100, both tasks must exhaust patience 10 |
| Seeds | Split 43, training 42 |

All splits use ordered retained_original_step_ids with original generator context. Labels serve as targets only. Train with Step and Prefix BCE and stop gradients through Step in the filter. Each epoch uses its own complete model. Select Step and Prefix epochs separately by position VAL AUROC, AP and lower BCE. Combine Step from the first and event logits from the second with their respective encoders. Reuse saved VAL logits. Run frozen TEST once, verify saved predictions, waive model replay.

Status: [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
