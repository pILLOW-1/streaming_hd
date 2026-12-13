# Qwen H3 depth search

Selected event layers are Logic L28, Factuality L46. Each val_by_depth row stores layer, epoch, Prefix overall, pre and post in fractions.

## Step TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 91.404 | 90.126 |
| H3 fixed | 91.404 | 90.126 |
| H3 search | 91.404 | 90.126 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 86.191 | 90.588 |
| H3 fixed | 85.880 | 90.365 |
| H3 search | 86.348 | 90.167 |

## Step TEST A_pre (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 93.960 | 93.191 |
| H3 fixed | 93.960 | 93.191 |
| H3 search | 93.960 | 93.191 |

## Prefix TEST A_pre (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 94.999 | 95.045 |
| H3 fixed | 94.934 | 95.430 |
| H3 search | 95.453 | 94.958 |

## Step TEST A_post (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 85.690 | 87.344 |
| H3 fixed | 85.690 | 87.344 |
| H3 search | 85.690 | 87.344 |

## Prefix TEST A_post (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 53.890 | 72.663 |
| H3 fixed | 52.671 | 69.995 |
| H3 search | 52.955 | 70.899 |

## Prefix VAL selection audit

| Measurement | Logic | Fact |
|---|---:|---:|
| WD post | 59.51 | 66.79 |
| Maximum post across all depths | 59.29 (L44) | 66.48 (L46) |
| Selected post | 57.98 (L28) | 66.48 (L46) |
| Selection | Fallback by overall | Eligible |

No depth in Logic matched the WD overall score. In both domains even the maximum post score across the 64 epoch-selected candidates fell below WD. Only selected depths were evaluated on TEST. This is a development analysis after prior comparisons on the same split.
