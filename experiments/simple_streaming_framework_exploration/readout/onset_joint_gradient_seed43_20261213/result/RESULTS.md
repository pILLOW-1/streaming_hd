# H3 joint training on Qwen

H3 uses archived frozen Step scores and a separate event depth. J1 and J2 fit all heads from scratch at a common depth. Only J2 passes gradients through the onset weights. All arms detach the direct Step input to the state filter.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 91.404 | 90.126 | 87.380 |
| J1 | 91.596 | 90.235 | 86.046 |
| J2 | 91.550 | 90.064 | 87.104 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 85.880 | 90.365 | 79.587 |
| J1 | 85.806 | 89.798 | 78.929 |
| J2 | 85.804 | 90.351 | 78.344 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 93.960 | 93.191 | 91.604 |
| J1 | 93.939 | 93.181 | 90.963 |
| J2 | 93.903 | 93.088 | 91.850 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 94.934 | 95.430 | 95.710 |
| J1 | 94.561 | 94.784 | 96.183 |
| J2 | 94.437 | 95.092 | 95.612 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 85.690 | 87.344 | 86.201 |
| J1 | 86.357 | 87.560 | 84.673 |
| J2 | 86.290 | 87.319 | 85.778 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 52.671 | 69.995 | 67.641 |
| J1 | 53.693 | 69.746 | 66.146 |
| J2 | 54.140 | 71.283 | 65.551 |

## Step VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 94.423 | 90.108 | 84.354 |
| J1 | 94.609 | 90.149 | 83.212 |
| J2 | 94.634 | 90.034 | 84.054 |

## Prefix VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 86.135 | 89.477 | 75.069 |
| J1 | 85.687 | 88.718 | 74.824 |
| J2 | 85.741 | 88.756 | 74.501 |

## Step VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 95.749 | 93.483 | 89.889 |
| J1 | 95.783 | 93.359 | 90.301 |
| J2 | 95.783 | 93.319 | 90.795 |

## Prefix VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 90.621 | 94.459 | 95.246 |
| J1 | 90.171 | 93.586 | 95.146 |
| J2 | 90.193 | 93.818 | 93.974 |

## Step VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 89.988 | 87.083 | 83.158 |
| J1 | 90.683 | 87.272 | 81.681 |
| J2 | 90.793 | 87.090 | 82.597 |

## Prefix VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 58.808 | 66.452 | 64.403 |
| J1 | 58.375 | 66.224 | 64.082 |
| J2 | 58.624 | 65.363 | 64.207 |

## Selected Step depth / event depth / epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 48 / 47 / 5 | 47 / 47 / 8 | 47 / 34 / 14 |
| J1 | 48 / 48 / 9 | 47 / 47 / 6 | 35 / 35 / 14 |
| J2 | 48 / 48 / 9 | 47 / 47 / 8 | 45 / 45 / 14 |
