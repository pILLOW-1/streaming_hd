# Qwen H3 depth search

Selected event layers are Factuality L46. Each val_by_depth row stores layer, epoch, Prefix overall, pre and post in fractions.

## Step TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 90.126 |
| H3 fixed |  | 90.126 |
| H3 search |  | 90.126 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 90.588 |
| H3 fixed |  | 90.365 |
| H3 search |  | 90.167 |

## Step TEST A_pre (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 93.191 |
| H3 fixed |  | 93.191 |
| H3 search |  | 93.191 |

## Prefix TEST A_pre (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 95.045 |
| H3 fixed |  | 95.430 |
| H3 search |  | 94.958 |

## Step TEST A_post (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 87.344 |
| H3 fixed |  | 87.344 |
| H3 search |  | 87.344 |

## Prefix TEST A_post (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD |  | 72.663 |
| H3 fixed |  | 69.995 |
| H3 search |  | 70.899 |
