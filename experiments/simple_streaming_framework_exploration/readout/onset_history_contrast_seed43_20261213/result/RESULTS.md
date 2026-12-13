# Qwen onset history contrasts

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| H1 | 91.404 | 90.126 | 87.380 |
| H2 | 91.404 | 90.126 | 87.380 |
| H3 | 91.404 | 90.126 | 87.380 |
| H4 | 91.404 | 90.126 | 87.380 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| H1 | 86.315 | 90.403 | 78.195 |
| H2 | 86.129 | 90.682 | 78.092 |
| H3 | 85.880 | 90.365 | 79.587 |
| H4 | 86.032 | 90.478 | 78.300 |

## Step TEST A_post (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 85.690 | 87.344 | 86.201 |
| H1 | 85.690 | 87.344 | 86.201 |
| H2 | 85.690 | 87.344 | 86.201 |
| H3 | 85.690 | 87.344 | 86.201 |
| H4 | 85.690 | 87.344 | 86.201 |

## Prefix TEST A_post (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 53.890 | 72.663 | 64.852 |
| H1 | 53.082 | 69.445 | 65.392 |
| H2 | 53.679 | 71.549 | 65.315 |
| H3 | 52.671 | 69.995 | 67.641 |
| H4 | 53.434 | 69.950 | 65.695 |

## Step TEST A_pre (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 93.960 | 93.191 | 91.604 |
| H1 | 93.960 | 93.191 | 91.604 |
| H2 | 93.960 | 93.191 | 91.604 |
| H3 | 93.960 | 93.191 | 91.604 |
| H4 | 93.960 | 93.191 | 91.604 |

## Prefix TEST A_pre (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 94.999 | 95.045 | 94.652 |
| H1 | 95.377 | 95.614 | 95.475 |
| H2 | 94.976 | 95.440 | 95.336 |
| H3 | 94.934 | 95.430 | 95.710 |
| H4 | 94.920 | 95.582 | 95.312 |

## Selected event depths and epochs (layer / epoch)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| H1 | 47 / 1 | 47 / 2 | 34 / 3 |
| H2 | 47 / 6 | 47 / 23 | 34 / 3 |
| H3 | 47 / 5 | 47 / 8 | 34 / 14 |
| H4 | 47 / 8 | 47 / 7 | 34 / 3 |

## Prefix post-error pairs by positive type (%)

Each cell compares new-error positives / positives without a new Step error against the same recovered negatives. Their weighted mean is Prefix A_post. Computed from saved scores only.

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 52.982 / 53.981 | 69.121 / 73.664 | 62.545 / 65.020 |
| H1 | 51.685 / 53.221 | 63.153 / 71.224 | 63.711 / 65.514 |
| H2 | 53.048 / 53.742 | 66.214 / 73.057 | 64.189 / 65.397 |
| H3 | 50.103 / 52.927 | 63.315 / 71.883 | 66.543 / 67.721 |
| H4 | 52.388 / 53.539 | 63.292 / 71.833 | 64.406 / 65.789 |

New-error share among Prefix positives is Logic 9.08%, Factuality 22.04%, Science 6.78%.
