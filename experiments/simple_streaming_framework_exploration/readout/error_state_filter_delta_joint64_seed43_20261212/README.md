# Jointly trained associative Delta memory

Test whether joint learning and independent layer selection improve recovery detection. Generator states correspond to the original text. Only ordered retained steps enter the detector on each split. Labels are targets only.

| Configuration | Heads | Layer selection |
|---|---|---|
| Current-step WD 0.01 | Three linear heads | Original VAL selection |
| Joint Delta memory | Three heads plus 32 x 32 associative memory | Fresh 64-layer VAL search |

Read the previous matrix with a normalized query. Add three linear residuals to the current logits. Write the tanh value prediction error along the normalized key with a sigmoid rate. Start each trajectory with zero memory. Initialize the residual readouts at zero. Train all heads and projections from scratch. No auxiliary loss.

| Training parameter | Value |
|---|---|
| Qwen Logic, Fact, Science | Layers 1 through 64 separately |
| Split and training seeds | 43 and 42 |
| Adam learning rate and weight decay | 0.001 and 0.01 |
| Loss | Step and Prefix marginal BCE, Step probability detached in filter |
| Batch | Whole trajectories until at least 256 retained positions |
| Epochs and patience | 100 and 10 |
| Selection | Joint VAL mean AUROC, then AP, then lower BCE |
| Evaluation | One frozen TEST per domain with saved-prediction checks |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.39 | 91.32 |  | 90.10 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.71 | 86.32 |  | 90.55 |
