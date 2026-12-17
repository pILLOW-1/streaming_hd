# Qwen event-contrastive state updates

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 91.404 | 90.126 | 87.380 |
| E1 | 91.596 | 90.235 |  |
| E2 | 91.596 | 89.868 |  |
| E3 | 91.596 | 90.126 |  |
| E4 | 91.596 | 90.126 |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 93.960 | 93.191 | 91.604 |
| E1 | 93.939 | 93.181 |  |
| E2 | 93.939 | 92.834 |  |
| E3 | 93.939 | 93.191 |  |
| E4 | 93.939 | 93.191 |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 85.690 | 87.344 | 86.201 |
| E1 | 86.357 | 87.560 |  |
| E2 | 86.357 | 87.176 |  |
| E3 | 86.357 | 87.344 |  |
| E4 | 86.357 | 87.344 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 86.191 | 90.588 | 77.535 |
| E1 | 86.533 | 90.415 |  |
| E2 | 86.356 | 90.400 |  |
| E3 | 86.532 | 90.300 |  |
| E4 | 86.386 | 90.282 |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 94.999 | 95.045 | 94.652 |
| E1 | 95.334 | 95.249 |  |
| E2 | 95.180 | 95.518 |  |
| E3 | 95.333 | 95.433 |  |
| E4 | 95.209 | 95.446 |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 53.890 | 72.663 | 64.852 |
| E1 | 54.257 | 70.971 |  |
| E2 | 53.993 | 69.817 |  |
| E3 | 54.250 | 69.656 |  |
| E4 | 54.025 | 69.514 |  |

## Selected layer / epoch

|Configuration|Logic|Fact|Science|
|---|---:|---:|---:|
| E1 | 48 / 9 | 47 / 6 |  |
| E2 | 48 / 9 | 47 / 5 |  |
| E3 | 48 / 9 | 47 / 8 |  |
| E4 | 48 / 9 | 47 / 8 |  |
