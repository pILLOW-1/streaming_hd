# Order-preserving filter on Qwen

TEST results in percent. Changes in percentage points use unrounded scores. Both detectors use current-step heads with weight decay 0.01 and independent VAL selection.

## Step AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 91.40 | 90.13 | 87.38 |
| Order-preserving | 91.96 | 90.23 | 87.19 |
| Change (pp) | +0.55 | +0.11 | -0.19 |

## Step A pre

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 93.96 | 93.19 | 91.60 |
| Order-preserving | 94.29 | 93.18 | 91.82 |
| Change (pp) | +0.33 | -0.01 | +0.21 |

## Step A post

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 85.69 | 87.34 | 86.20 |
| Order-preserving | 86.74 | 87.56 | 85.90 |
| Change (pp) | +1.05 | +0.22 | -0.30 |

## Prefix AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 86.19 | 90.59 | 77.53 |
| Order-preserving | 86.30 | 90.28 | 75.77 |
| Change (pp) | +0.11 | -0.31 | -1.76 |

## Prefix A pre

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 95.00 | 95.04 | 94.65 |
| Order-preserving | 94.11 | 94.74 | 92.80 |
| Change (pp) | -0.89 | -0.31 | -1.85 |

## Prefix A post

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 | 53.89 | 72.66 | 64.85 |
| Order-preserving | 57.64 | 72.36 | 63.15 |
| Change (pp) | +3.75 | -0.31 | -1.70 |

## Selected checkpoints

- Logic layer 46, epoch 11, 10228 positions
- Factuality layer 47, epoch 6, 3897 positions
- Science layer 46, epoch 3, 32454 positions

All positives are shared. Negatives split by whether an earlier retained Prefix was positive. Saved-score checks include coverage, labels, pair counts, AUROC decomposition and the 64-layer VAL ranking. Additional replay waived by user.
