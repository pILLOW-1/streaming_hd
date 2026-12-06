# Fixed Prefix correction probes: Adam weight-decay sweep

All nine fits independently accepted. Fixed raw causal c_t only; no learnable pooling, PCA or normalization. Correction versus continuation is evaluated at previous adjacent Prefix=1/current Step=0 positions; current Prefix=0 is positive. This conditional binary diagnostic is not full detector performance.

Each cell is AUROC (%) at that arm's best trained VAL checkpoint. Frozen layers: Logic 1, Fact 39, Science 29.

## TRAIN

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| WD1e-4 | | 80.52 | | 85.48 | 96.80 |
| WD1e-3 | | 80.38 | | 85.31 | 96.75 |
| WD1e-2 | | 78.89 | | 76.54 | 96.22 |

## VAL

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| WD1e-4 | | 61.27 | | 59.94 | 69.17 |
| WD1e-3 | | 61.33 | | 62.10 | 69.10 |
| WD1e-2 | | 61.81 | | 63.31 | 68.23 |

Increasing decay from 1e-4 to 1e-2 changes selected VAL by +3.37 percentage points in Logic, -0.94 in Fact and +0.54 in Science. Logic has a smaller TRAIN/VAL gap. The sweep does not establish a uniform improvement. Science selects epoch 1 for every arm; early overfitting remains. Single seed, preselected layers and VAL selection limit the conclusion. No TEST inference was performed.

## Training parameters

| Parameter | Value |
|---|---|
| Input | Frozen causal exponential Prefix c_t, 5120 dimensions |
| Head | Default linear seed42, identical across arms |
| Optimizer | Adam lr1e-3, betas0.9/0.999, eps1e-8 |
| Weight decay | Coupled Adam, weight and bias: 1e-4/1e-3/1e-2 |
| Batch | Random positions256, seed42, identical epoch orders |
| Selection | Best trained VAL AUROC then AP, max100epochs, patience10 |
| TEST | Zero evaluations |
| Compute | One CPU5m 4vCPU/32GB, 0.26USD/hour; terminated after verified return |

## Epochs

| Domain | Decay | Best epoch | Trained epochs | Updates |
|---|---:|---:|---:|---:|
| Logic | 0.0001 | 23 | 33 | 462 |
| Logic | 0.001 | 64 | 74 | 1036 |
| Logic | 0.01 | 23 | 33 | 462 |
| Factuality | 0.0001 | 27 | 37 | 740 |
| Factuality | 0.001 | 27 | 37 | 740 |
| Factuality | 0.01 | 27 | 37 | 740 |
| Science | 0.0001 | 1 | 11 | 2695 |
| Science | 0.001 | 1 | 11 | 2695 |
| Science | 0.01 | 1 | 11 | 2695 |

![Selected TRAIN/VAL versus decay](figures/selected_vs_weight_decay.png)

![VAL curves](figures/val_auroc.png)

![TRAIN/VAL curves](figures/train_val_auroc.png)

![TRAIN BCE](figures/train_bce.png)

Saved curves, predictions and checkpoints were independently verified without model replay. Only numeric curves and code are published; features, position IDs and weights remain private. GPU inventory attempts created no GPU pod. The first CPU mount attempt was closed without training; replacement CPU5 mounted the original retained volume.
