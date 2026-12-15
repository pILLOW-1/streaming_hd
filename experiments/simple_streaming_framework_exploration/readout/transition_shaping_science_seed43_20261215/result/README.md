# Transition shaping on Qwen Science, layer 47

TRAIN / VAL diagnostic only. No TEST. Scores are AUROC (%). WD is the archived reference. E0 through E3 only detect events. E4ctrl and E4 fit all three heads from scratch.

## Step

| Arm | Science |
|---|---:|
| WD | 84.354 |
| E0 |  |
| E1 |  |
| E2 |  |
| E3 |  |
| E4ctrl | 84.023 |
| E4 | 84.354 |

## Prefix

| Arm | Science |
|---|---:|
| WD | 74.049 |
| E0 |  |
| E1 |  |
| E2 |  |
| E3 |  |
| E4ctrl | 74.347 |
| E4 | 73.971 |

## Prefix A_pre

| Arm | Science |
|---|---:|
| WD | 92.533 |
| E0 |  |
| E1 |  |
| E2 |  |
| E3 |  |
| E4ctrl | 95.296 |
| E4 | 92.083 |

## Prefix A_post

| Arm | Science |
|---|---:|
| WD | 64.279 |
| E0 |  |
| E1 |  |
| E2 |  |
| E3 |  |
| E4ctrl | 63.274 |
| E4 | 64.397 |

## Event discrimination

| Arm | Epoch | Correction TRAIN | VAL | Matched VAL | Re-entry TRAIN | VAL | Matched VAL |
|---|---:|---:|---:|---:|---:|---:|---:|
| WD |  |  | 57.85 |  |  | 57.88 |  |
| E0 | 8 | 67.76 | 58.34 | 55.55 | 75.94 | 67.11 | 60.24 |
| E1 | 2 | 54.66 | 51.44 | 52.10 | 56.04 | 51.91 | 52.71 |
| E2 | 10 | 52.90 | 51.37 | 51.65 | 53.50 | 52.26 | 53.02 |
| E3 | 13 | 55.77 | 51.79 | 52.15 | 58.41 | 52.97 | 53.04 |
| E4ctrl | 14 | 61.81 | 56.96 | 57.92 | 61.48 | 57.96 | 53.86 |
| E4 | 3 | 59.28 | 57.96 | 58.16 | 61.91 | 58.48 | 55.74 |

WD re-entry inverted from saved marginals, setting zero where previous recovered mass times (1-q) <= 1e-9. Other event scores read directly.

Matched VAL counts only pairs in the same log2 bins of previous Prefix run length, current step index and retained token count. Pairs are weighted equally. Gold history defines evaluation groups only. Correction is evaluated after an unresolved step and re-entry after recovery, both restricted to Step 0. Pre and post use all Prefix positives against negatives before and after first error respectively.

Each arm was checked from saved validation predictions for original position and label coverage. Event AUROC was independently checked by rank counting. Joint Prefix scores were reconstructed from event rates and Step scores.
