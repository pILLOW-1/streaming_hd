# History conflict kappa on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| E1 | 94.423 | 90.108 | 84.354 |  |  |
| E2 | 94.609 | 90.168 | 84.354 |  |  |
| E3 | 94.609 | 90.108 | 84.354 |  |  |
| E4 | 93.310 | 90.014 | 83.875 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| E1 | 85.767 | 88.419 | 74.159 |  |  |
| E2 | 85.955 | 88.272 | 73.493 |  |  |
| E3 | 85.675 | 88.594 | 73.645 |  |  |
| E4 | 85.545 | 88.578 | 73.273 |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 |  |  |
| E1 | 95.749 | 93.483 | 89.889 |  |  |
| E2 | 95.783 | 93.516 | 89.889 |  |  |
| E3 | 95.783 | 93.483 | 89.889 |  |  |
| E4 | 94.486 | 93.050 | 89.516 |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 |  |  |
| E1 | 90.546 | 93.685 | 93.976 |  |  |
| E2 | 90.437 | 93.777 | 92.762 |  |  |
| E3 | 90.347 | 93.740 | 93.455 |  |  |
| E4 | 90.058 | 93.700 | 92.287 |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 |  |  |
| E1 | 89.988 | 87.083 | 83.158 |  |  |
| E2 | 90.683 | 87.169 | 83.158 |  |  |
| E3 | 90.683 | 87.083 | 83.158 |  |  |
| E4 | 89.379 | 87.293 | 82.656 |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 |  |  |
| E1 | 56.659 | 64.080 | 63.684 |  |  |
| E2 | 58.659 | 62.834 | 63.307 |  |  |
| E3 | 57.213 | 64.808 | 63.174 |  |  |
| E4 | 58.061 | 64.909 | 63.223 |  |  |

## Cross-trajectory checks

Use all eligible VAL pairs across trajectories in the training position window. Report mean ranking accuracy in percent across ordered trajectory pairs, counting ties as half. Use Step and marginal Prefix scores, with no label input to the detector. Training optimizes conditional Prefix scores. Kappa is reconstructed as (p - q)/(1 - q) from saved predictions on exactly the same pairs. These restricted comparisons are distinct from overall AUROC.

### Step matched

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 79.221 | 84.237 | 83.516 |  |  |
| E1 | 79.221 | 84.237 | 83.516 |  |  |
| E2 | 81.169 | 84.592 | 83.516 |  |  |
| E3 | 81.169 | 84.237 | 83.516 |  |  |
| E4 | 75.974 | 84.648 | 85.886 |  |  |

### Step conflict

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.141 | 81.744 | 81.724 |  |  |
| E1 | 89.141 | 81.744 | 81.724 |  |  |
| E2 | 89.738 | 80.875 | 81.724 |  |  |
| E3 | 89.738 | 81.744 | 81.724 |  |  |
| E4 | 89.524 | 83.547 | 83.633 |  |  |

### Prefix matched

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 53.386 | 60.276 | 49.371 |  |  |
| E1 | 47.318 | 57.501 | 49.700 |  |  |
| E2 | 42.528 | 59.225 | 48.352 |  |  |
| E3 | 41.342 | 59.608 | 49.086 |  |  |
| E4 | 40.431 | 60.332 | 52.533 |  |  |

### Prefix conflict

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 46.683 | 48.597 | 39.867 |  |  |
| E1 | 41.824 | 46.444 | 41.551 |  |  |
| E2 | 39.587 | 48.006 | 39.468 |  |  |
| E3 | 38.293 | 48.202 | 42.354 |  |  |
| E4 | 41.607 | 48.359 | 44.901 |  |  |

### Kappa matched

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 53.476 | 60.304 | 50.642 |  |  |
| E1 | 46.674 | 58.275 | 51.536 |  |  |
| E2 | 41.983 | 59.801 | 49.914 |  |  |
| E3 | 41.583 | 59.240 | 50.438 |  |  |
| E4 | 40.166 | 60.344 | 53.805 |  |  |

### Kappa conflict

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 45.395 | 48.889 | 39.976 |  |  |
| E1 | 40.390 | 46.662 | 42.159 |  |  |
| E2 | 37.839 | 48.495 | 39.550 |  |  |
| E3 | 37.178 | 48.813 | 43.078 |  |  |
| E4 | 40.139 | 49.748 | 45.301 |  |  |

## TRAIN coverage

Entries show batches with an eligible pair divided by all batches, followed by the number using cross-trajectory pairs in parentheses. Raw counts include all epochs through early stopping.

### Prefix

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | 1317/2234 (557) | 721/747 (715) | 2541/2674 (1642) |  |  |
| E2 | 849/1841 (182) | 588/622 (547) | 2254/2674 (751) |  |  |
| E3 | 1024/1841 (294) | 705/747 (670) | 2534/2674 (1318) |  |  |
| E4 | 701/1256 (197) | 705/747 (670) | 2534/2674 (1318) |  |  |

### Step

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | off | off | off |  |  |
| E2 | off | off | off |  |  |
| E3 | off | off | off |  |  |
| E4 | 821/1256 (271) | 746/747 (734) | 2653/2674 (1514) |  |  |

## return vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -4.044 | +1.293 | -0.270 |  |  |
| E2 | -0.969 | +0.631 | +0.154 |  |  |
| E3 | -2.257 | +0.145 | -1.145 |  |  |
| E4 | +0.528 | -0.265 | -1.359 |  |  |

## persist vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -2.997 | -3.962 | -0.527 |  |  |
| E2 | -1.127 | -4.571 | -1.296 |  |  |
| E3 | -2.773 | -2.683 | -0.800 |  |  |
| E4 | -2.092 | -2.361 | -0.810 |  |  |

## persist vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.973 | -0.121 | -1.537 |  |  |
| E2 | +2.212 | -2.256 | -0.605 |  |  |
| E3 | -0.808 | -0.676 | -2.104 |  |  |
| E4 | +1.757 | -0.653 | -2.691 |  |  |

## return vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -3.315 | -3.878 | +1.188 |  |  |
| E2 | -2.397 | -2.149 | -0.639 |  |  |
| E3 | -2.126 | -3.061 | +0.378 |  |  |
| E4 | -2.065 | -2.802 | +0.402 |  |  |

Pairs compare positions with prior Prefix error and no current Step error. Return and repair are opposite flips. Persist and recovered denote unchanged states. These are descriptive comparisons on reused VAL splits.

## What drives the change in post-error ranking?

Entries are contributions to the total change in Prefix A_post versus WD, in pp. Divide the change in correctly ordered pairs (ties count half) by the number of all post-error pairs. All negatives are recovered. Positive groups cover persistence, re-entry without a new Step error, and all remaining positives (new Step error or Prefix positive without previous error history). Use the [saved WD decomposition](../../state_pair_attribution_seed43_20261213/result/) for denominators.

### Persistence

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -1.822 | -1.820 | -0.609 |  |  |
| E2 | -0.291 | -2.753 | -0.915 |  |  |
| E3 | -1.672 | -1.416 | -0.883 |  |  |
| E4 | -0.899 | -1.264 | -0.997 |  |  |

### Re-entry

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.660 | -0.090 | +0.097 |  |  |
| E2 | -0.397 | -0.052 | -0.052 |  |  |
| E3 | -0.409 | -0.089 | +0.003 |  |  |
| E4 | -0.286 | -0.090 | -0.000 |  |  |

### Remaining

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.372 | -0.800 | -0.082 |  |  |
| E2 | -0.166 | -1.152 | -0.004 |  |  |
| E3 | -0.219 | -0.478 | -0.224 |  |  |
| E4 | -0.266 | -0.529 | -0.058 |  |  |
