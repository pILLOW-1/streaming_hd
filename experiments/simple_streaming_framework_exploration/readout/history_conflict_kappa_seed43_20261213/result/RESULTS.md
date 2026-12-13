# History conflict kappa on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 |  |  |  |
| E1 | 94.423 | 90.108 |  |  |  |
| E2 | 94.609 | 90.168 |  |  |  |
| E3 | 94.609 | 90.108 |  |  |  |
| E4 | 93.310 | 90.014 |  |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 |  |  |  |
| E1 | 85.767 | 88.419 |  |  |  |
| E2 | 85.955 | 88.272 |  |  |  |
| E3 | 85.675 | 88.594 |  |  |  |
| E4 | 85.545 | 88.578 |  |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 |  |  |  |
| E1 | 95.749 | 93.483 |  |  |  |
| E2 | 95.783 | 93.516 |  |  |  |
| E3 | 95.783 | 93.483 |  |  |  |
| E4 | 94.486 | 93.050 |  |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 |  |  |  |
| E1 | 90.546 | 93.685 |  |  |  |
| E2 | 90.437 | 93.777 |  |  |  |
| E3 | 90.347 | 93.740 |  |  |  |
| E4 | 90.058 | 93.700 |  |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 |  |  |  |
| E1 | 89.988 | 87.083 |  |  |  |
| E2 | 90.683 | 87.169 |  |  |  |
| E3 | 90.683 | 87.083 |  |  |  |
| E4 | 89.379 | 87.293 |  |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 |  |  |  |
| E1 | 56.659 | 64.080 |  |  |  |
| E2 | 58.659 | 62.834 |  |  |  |
| E3 | 57.213 | 64.808 |  |  |  |
| E4 | 58.061 | 64.909 |  |  |  |

## Cross-trajectory checks

Use all eligible VAL pairs across trajectories in the training position window. Report mean ranking accuracy in percent across ordered trajectory pairs, counting ties as half. Use Step and marginal Prefix scores, with no label input to the detector. Training optimizes conditional Prefix scores. These restricted comparisons are distinct from overall AUROC.

### Step matched

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 79.221 | 84.237 |  |  |  |
| E1 | 79.221 | 84.237 |  |  |  |
| E2 | 81.169 | 84.592 |  |  |  |
| E3 | 81.169 | 84.237 |  |  |  |
| E4 | 75.974 | 84.648 |  |  |  |

### Step conflict

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.141 | 81.744 |  |  |  |
| E1 | 89.141 | 81.744 |  |  |  |
| E2 | 89.738 | 80.875 |  |  |  |
| E3 | 89.738 | 81.744 |  |  |  |
| E4 | 89.524 | 83.547 |  |  |  |

### Prefix matched

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 53.386 | 60.276 |  |  |  |
| E1 | 47.318 | 57.501 |  |  |  |
| E2 | 42.528 | 59.225 |  |  |  |
| E3 | 41.342 | 59.608 |  |  |  |
| E4 | 40.431 | 60.332 |  |  |  |

### Prefix conflict

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 46.683 | 48.597 |  |  |  |
| E1 | 41.824 | 46.444 |  |  |  |
| E2 | 39.587 | 48.006 |  |  |  |
| E3 | 38.293 | 48.202 |  |  |  |
| E4 | 41.607 | 48.359 |  |  |  |

## TRAIN coverage

Entries show batches with an eligible pair divided by all batches, followed by the number using cross-trajectory pairs in parentheses. Raw counts include all epochs through early stopping.

### Prefix

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | 1317/2234 (557) | 721/747 (715) |  |  |  |
| E2 | 849/1841 (182) | 588/622 (547) |  |  |  |
| E3 | 1024/1841 (294) | 705/747 (670) |  |  |  |
| E4 | 701/1256 (197) | 705/747 (670) |  |  |  |

### Step

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | off | off |  |  |  |
| E2 | off | off |  |  |  |
| E3 | off | off |  |  |  |
| E4 | 821/1256 (271) | 746/747 (734) |  |  |  |

## return vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -4.044 | +1.293 |  |  |  |
| E2 | -0.969 | +0.631 |  |  |  |
| E3 | -2.257 | +0.145 |  |  |  |
| E4 | +0.528 | -0.265 |  |  |  |

## persist vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -2.997 | -3.962 |  |  |  |
| E2 | -1.127 | -4.571 |  |  |  |
| E3 | -2.773 | -2.683 |  |  |  |
| E4 | -2.092 | -2.361 |  |  |  |

## persist vs repair (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.973 | -0.121 |  |  |  |
| E2 | +2.212 | -2.256 |  |  |  |
| E3 | -0.808 | -0.676 |  |  |  |
| E4 | +1.757 | -0.653 |  |  |  |

## return vs recovered (VAL AUROC change vs WD, pp)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -3.315 | -3.878 |  |  |  |
| E2 | -2.397 | -2.149 |  |  |  |
| E3 | -2.126 | -3.061 |  |  |  |
| E4 | -2.065 | -2.802 |  |  |  |

Pairs compare positions with prior Prefix error and no current Step error. Return and repair are opposite flips. Persist and recovered denote unchanged states. These are descriptive comparisons on reused VAL splits.

## What drives the change in post-error ranking?

Entries are contributions to the total change in Prefix A_post versus WD, in pp. Divide the change in correctly ordered pairs (ties count half) by the number of all post-error pairs. All negatives are recovered. Positive groups cover persistence, re-entry without a new Step error, and all remaining positives (new Step error or Prefix positive without previous error history). Use the [saved WD decomposition](../../state_pair_attribution_seed43_20261213/result/) for denominators.

### Persistence

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -1.822 | -1.820 |  |  |  |
| E2 | -0.291 | -2.753 |  |  |  |
| E3 | -1.672 | -1.416 |  |  |  |
| E4 | -0.899 | -1.264 |  |  |  |

### Re-entry

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.660 | -0.090 |  |  |  |
| E2 | -0.397 | -0.052 |  |  |  |
| E3 | -0.409 | -0.089 |  |  |  |
| E4 | -0.286 | -0.090 |  |  |  |

### Remaining

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| E1 | -0.372 | -0.800 |  |  |  |
| E2 | -0.166 | -1.152 |  |  |  |
| E3 | -0.219 | -0.478 |  |  |  |
| E4 | -0.266 | -0.529 |  |  |  |
