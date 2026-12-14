# Qwen event readout on VAL

Fixed WD layers. Separate domain fits. The WD row was verified against saved scores. Only aggregates retained for the new variants. No TEST or replay.

## Step AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 89.628 |
| difference | 94.423 | 90.108 | 84.354 | 89.628 |
| signed | 94.423 | 90.108 | 84.354 | 89.628 |
| reverse | 94.423 | 90.108 | 84.354 | 89.628 |
| repair_only | 94.423 | 90.108 | 84.354 | 89.628 |

## Prefix AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 83.220 |
| difference | 86.666 | 88.898 | 73.987 | 83.184 |
| signed | 86.680 | 88.780 | 74.049 | 83.170 |
| reverse | 86.641 | 89.076 | 73.992 | 83.236 |
| repair_only | 86.639 | 88.799 | 74.046 | 83.161 |

## Prefix pre AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 92.465 |
| difference | 91.134 | 93.629 | 92.498 | 92.420 |
| signed | 91.147 | 93.654 | 92.525 | 92.442 |
| reverse | 91.102 | 93.702 | 92.499 | 92.434 |
| repair_only | 91.112 | 93.670 | 92.523 | 92.435 |

## Prefix post AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 63.528 |
| difference | 59.454 | 67.036 | 64.203 | 63.564 |
| signed | 59.470 | 66.256 | 64.282 | 63.336 |
| reverse | 59.468 | 67.696 | 64.209 | 63.791 |
| repair_only | 59.396 | 66.289 | 64.279 | 63.321 |

## Correction AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 44.161 | 61.605 | 57.853 | 54.540 |
| difference | 44.904 | 61.808 | 57.847 | 54.853 |
| signed | 44.830 | 61.354 | 57.947 | 54.711 |
| reverse | 43.610 | 61.299 | 57.737 | 54.215 |
| repair_only | 44.830 | 61.354 | 57.947 | 54.711 |

## Re-entry AUROC (%)

| Arm | Logic | Fact | Science | Avg |
|---|---:|---:|---:|---:|
| WD | 59.275 | 49.215 | 57.882 | 55.457 |
| difference | 60.060 | 49.064 | 57.878 | 55.667 |
| signed | 60.322 | 49.864 | 57.897 | 56.028 |
| reverse | 58.134 | 48.783 | 57.830 | 54.916 |
| repair_only | 59.275 | 49.215 | 57.882 | 55.457 |
