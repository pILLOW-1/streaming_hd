# ReProbe Step evidence extraction

Which part of ReProbe improves detection with identical current-step masked mean pooling and a common classifier?

| Arm | Projection | Encoder |
|---|---|---|
| E0 | Linear | None |
| E1 | ReProbe MLP | None |
| E2 | ReProbe MLP | Residual FFN and normalization |
| E3 | ReProbe MLP | Full ReProbe Transformer (16 heads) |

| Parameter | Setting |
|---|---|
| Qwen3.8-27B | Logic 47, Factuality 48, Science 49 (ReProbe selections) |
| Split / fit seed | 43 / 42 |
| Optimizer | AdamW 0.0005, decay 0.1 except biases and LayerNorm |
| Schedule | 5 epochs, 5% warmup, linear decay, clip 1 |
| Batch | 128 shuffled steps with length-bucketed microbatches |
| Loss | Correctness BCE, positive weight 3 |
| Readout | Masked mean then 512 to 512 to 1 MLP |

Construct each trajectory from ordered retained_original_step_ids before detection on TRAIN, VAL and TEST. Frozen generator token representations follow the original text; original IDs are retained on outputs. Labels are targets only. Fit independently from scratch. Select each arm by Step VAL AUROC, AP, then lower BCE. Evaluate frozen TEST once. Independent replay waived by user. Step only, no Prefix detector.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
