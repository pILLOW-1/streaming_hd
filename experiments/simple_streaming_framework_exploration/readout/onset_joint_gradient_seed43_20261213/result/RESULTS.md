# H3 joint training on Qwen

H3 uses archived frozen Step scores and a separate event depth. J1 and J2 fit all heads from scratch at a common depth. Only J2 passes gradients through the onset weights. All arms detach the direct Step input to the state filter.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 91.404 | 90.126 |  |
| J1 | 91.596 | 90.235 |  |
| J2 | 91.550 | 90.064 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 85.880 | 90.365 |  |
| J1 | 85.806 | 89.798 |  |
| J2 | 85.804 | 90.351 |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 93.960 | 93.191 |  |
| J1 | 93.939 | 93.181 |  |
| J2 | 93.903 | 93.088 |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 94.934 | 95.430 |  |
| J1 | 94.561 | 94.784 |  |
| J2 | 94.437 | 95.092 |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 85.690 | 87.344 |  |
| J1 | 86.357 | 87.560 |  |
| J2 | 86.290 | 87.319 |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 52.671 | 69.995 |  |
| J1 | 53.693 | 69.746 |  |
| J2 | 54.140 | 71.283 |  |

## Step VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 94.423 | 90.108 |  |
| J1 | 94.609 | 90.149 |  |
| J2 | 94.634 | 90.034 |  |

## Prefix VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 86.135 | 89.477 |  |
| J1 | 85.687 | 88.718 |  |
| J2 | 85.741 | 88.756 |  |

## Step VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 95.749 | 93.483 |  |
| J1 | 95.783 | 93.359 |  |
| J2 | 95.783 | 93.319 |  |

## Prefix VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 90.621 | 94.459 |  |
| J1 | 90.171 | 93.586 |  |
| J2 | 90.193 | 93.818 |  |

## Step VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 89.988 | 87.083 |  |
| J1 | 90.683 | 87.272 |  |
| J2 | 90.793 | 87.090 |  |

## Prefix VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 58.808 | 66.452 |  |
| J1 | 58.375 | 66.224 |  |
| J2 | 58.624 | 65.363 |  |

## Selected Step depth / event depth / epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 | 48 / 47 / 5 | 47 / 47 / 8 |  |
| J1 | 48 / 48 / 9 | 47 / 47 / 6 |  |
| J2 | 48 / 48 / 9 | 47 / 47 / 8 |  |
