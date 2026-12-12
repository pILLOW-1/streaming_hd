# Qwen error episode diagnostics on VAL

An episode starts when Prefix changes from zero to one, with an initially clean history. For an earlier onset j and a later step t, the positive target means that every retained Prefix label from j through t equals one. Later re-entry does not revive an old episode. The same step can occur in several pairs. These AUROCs do not measure Step or Prefix detection.

## Exact-distance matched AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| A · Current | 64.90 | 58.05 | 67.09 | 65.66 | 71.07 |
| B · Distance | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 |
| C · Current + distance | 64.93 | 58.09 | 67.07 | 65.66 | 71.19 |
| D · Add onset interaction | 67.02 | 67.87 | 69.48 | 66.65 | 76.60 |
| D · Random other-trajectory onset | 53.13 | 54.91 | 58.94 | 51.88 | 57.01 |
| C · Predicted onset | 41.03 | 56.00 | 62.16 | 61.70 | 67.61 |
| D · Predicted onset | 40.49 | 61.89 | 62.32 | 54.24 | 70.93 |
| D minus C, oracle (pp) | +2.10 | +9.79 | +2.42 | +0.99 | +5.41 |
| D minus C, predicted (pp) | -0.54 | +5.89 | +0.16 | -7.46 | +3.32 |

## All-pair AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| A · Current | 72.40 | 57.31 | 79.16 | 69.41 | 79.35 |
| B · Distance | 67.93 | 52.61 | 67.54 | 58.70 | 66.75 |
| C · Current + distance | 72.32 | 57.29 | 79.43 | 69.39 | 79.06 |
| D · Add onset interaction | 72.31 | 67.61 | 77.76 | 69.22 | 84.36 |
| D · Random other-trajectory onset | 54.70 | 55.39 | 65.33 | 53.85 | 61.06 |
| C · Predicted onset | 35.64 | 54.36 | 71.15 | 65.38 | 72.85 |
| D · Predicted onset | 33.69 | 60.03 | 64.80 | 58.77 | 77.38 |
| D minus C, oracle (pp) | -0.01 | +10.32 | -1.67 | -0.16 | +5.30 |
| D minus C, predicted (pp) | -1.95 | +5.66 | -6.35 | -6.61 | +4.54 |

## Pair counts and onset coverage

| Configuration | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| layer | 48 | 47 | 47 | 47 | 48 |
| train_pairs | 49,614 | 10,676 | 4,716,389 | 19,699,233 | 88,985 |
| eligible | 49,585 | 9,407 | 4,463,306 | 19,679,494 | 88,913 |
| val_pairs | 20,410 | 4,649 | 1,984,754 | 6,409,076 | 85,808 |
| val_positive | 908 | 1,753 | 17,104 | 46,570 | 5,939 |
| Earlier crossing available (%) | 74.43 | 86.13 | 98.82 | 99.78 | 98.50 |
| Same onset as pair (%) | 0.68 | 13.98 | 0.17 | 0.12 | 2.79 |

## Epoch selected / trained

| Configuration | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| A | 1 / 11 | 2 / 12 | 4 / 14 | 30 / 40 | 2 / 12 |
| B | 8 / 18 | 7 / 17 | 19 / 29 | 2 / 12 | 1 / 11 |
| C | 1 / 11 | 2 / 12 | 4 / 14 | 30 / 40 | 2 / 12 |
| D | 1 / 11 | 13 / 23 | 2 / 12 | 3 / 13 | 1 / 11 |

## Interpretation and limits

Matched AUROC compares positives and negatives at exactly equal retained-step distance from the reference onset. Strata are weighted by positive-negative comparison counts. Distance alone ties by construction. Training bins are 1, 2–3, 4–7, 8–15 and 16 or more.

The random control draws another trajectory’s onset with replacement and preserves the original lag. It also changes question identity. A fall in AUROC alone cannot establish semantic error matching.

Predicted-onset readouts use the latest strictly earlier upward crossing at 0.5 from archived reference VAL scores. No crossing gives score zero. Both readouts retain the original evaluation pairs and matching strata. When one current step has several reference onsets, it receives a common predicted-onset score despite potentially different targets. Same-onset frequency is a pair statistic, not onset recall.

Single training seed. Checkpoints selected on this VAL set. No TEST. Pair counts do not imply independent samples.

## Decision

All five matched oracle differences favor D. Only Fact and Multi-hop exceed 3 pp, lose the advantage with random other-trajectory onsets and retain a positive gain with predicted onsets. This exploratory result motivates a within-trajectory onset control before treating the interaction as error-specific.
