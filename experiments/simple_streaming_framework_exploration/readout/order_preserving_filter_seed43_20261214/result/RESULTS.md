# Order-preserving filter on Qwen

TEST results in percent. Changes in percentage points use unrounded scores. Both detectors use current-step heads with weight decay 0.01 and independent VAL selection.

## Step AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 90.13 |  |
| Order-preserving |  | 90.23 |  |
| Change (pp) |  | +0.11 |  |

## Step A pre

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 93.19 |  |
| Order-preserving |  | 93.18 |  |
| Change (pp) |  | -0.01 |  |

## Step A post

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 87.34 |  |
| Order-preserving |  | 87.56 |  |
| Change (pp) |  | +0.22 |  |

## Prefix AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 90.59 |  |
| Order-preserving |  | 90.28 |  |
| Change (pp) |  | -0.31 |  |

## Prefix A pre

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 95.04 |  |
| Order-preserving |  | 94.74 |  |
| Change (pp) |  | -0.31 |  |

## Prefix A post

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 |  | 72.66 |  |
| Order-preserving |  | 72.36 |  |
| Change (pp) |  | -0.31 |  |

## Selected checkpoints

- Factuality layer 47, epoch 6, 3897 positions

All positives are shared. Negatives split by whether an earlier retained Prefix was positive. Saved-score checks include coverage, labels, pair counts, AUROC decomposition and the 64-layer VAL ranking. Additional replay waived by user.
