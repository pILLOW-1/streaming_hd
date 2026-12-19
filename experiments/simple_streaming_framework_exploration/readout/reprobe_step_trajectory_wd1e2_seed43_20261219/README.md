# ReProbe Step under the main training protocol

Measure how the original Step probe responds to trajectory batches and the filter optimizer. Keep the existing ReProbe baseline unchanged.

| Configuration | Readout | Objective |
|---|---|---|
| ReProbeStepWD | Frozen Qwen tokens, original two-layer projection, one 16-head transformer, masked mean and classification MLP | Unweighted Step BCE, negative correctness logit |

| Training parameter | Value |
|---|---|
| Domains | Logic, Fact, Science, independent fits |
| Split / fit seeds | 43 / 42 |
| Layer | 1 to 64 independently |
| Batch | Complete shuffled trajectories to 256 retained positions, with overflow and final remainder |
| Adam | LR 0.001, weight decay 0.01, constant LR |
| Epochs | 100 maximum, patience 10 |

Use ordered retained_original_step_ids on every split. Each step reads only its own frozen tokens from the original text. Labels are targets and evaluation groups only. Preserve original position IDs. Select by Step VAL AUROC, AP, lower BCE and lower layer. Evaluate the frozen winner once on TEST. Verify saved predictions, no model replay per user waiver. Previously inspected splits. Prefix is outside scope.

The original one-hour cap was extended by up to 90 minutes for unfinished searches only. Strictly outperformed checkpoints are pruned after verification. Candidate metrics and selected weights are retained. Independent model replay was waived by request.

Status: Logic, Factuality accepted. Remaining searches incomplete.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeStepWD | 90.678 | 88.748 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeStepWD |  |  |  |
