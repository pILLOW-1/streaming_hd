# Science absolute change gate

Freeze the sole Science VAL arm with unchanged Step and at least two points of overall Prefix gain and two points of post gain. Estimate whether the gain survives on archived predictions.

| Configuration | State update |
|---|---|
| WD | Original reference |
| Change | Weight WD conditional carry by its absolute difference from previous WD Prefix. Retain the previous revised state with remaining weight and recompose with WD Step |

| Training parameter | Value |
|---|---|
| Training | None. Original WD 0.01, seed43 split. Original generator features. Retained steps in order, targets for metrics only |
| Selection | [VAL screen](../selective_state_write_seed43_20261213/result/RESULTS.md), frozen before TEST |
| Evaluation | Once on saved Science predictions. Verify original IDs, labels, coverage, probabilities and independent tie-adjusted ranks. Extra replay waived by user. Prior exploratory TEST history limits interpretation |
| Status | Verified from saved predictions. Script pin uses Windows CRLF, executed source uses identical text with LF |

## Step TEST AUROC (%)

| Arm | Science |
|---|---:|
| WD | 87.380 |
| Change | 87.380 |

## Step TEST A_pre (%)

| Arm | Science |
|---|---:|
| WD | 91.604 |
| Change | 91.604 |

## Step TEST A_post (%)

| Arm | Science |
|---|---:|
| WD | 86.201 |
| Change | 86.201 |

## Prefix TEST AUROC (%)

| Arm | Science |
|---|---:|
| WD | 77.535 |
| Change | 78.526 |

## Prefix TEST A_pre (%)

| Arm | Science |
|---|---:|
| WD | 94.652 |
| Change | 95.458 |

## Prefix TEST A_post (%)

| Arm | Science |
|---|---:|
| WD | 64.852 |
| Change | 65.981 |
