# H3 joint training on Qwen

H3 uses archived frozen Step scores and a separate event depth. J1 and J2 fit all heads from scratch at a common depth. Only J2 passes gradients through the onset weights. All arms detach the direct Step input to the state filter.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 90.126 |  |
| J1 |  | 90.235 |  |
| J2 |  | 90.064 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 90.365 |  |
| J1 |  | 89.798 |  |
| J2 |  | 90.351 |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 93.191 |  |
| J1 |  | 93.181 |  |
| J2 |  | 93.088 |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 95.430 |  |
| J1 |  | 94.784 |  |
| J2 |  | 95.092 |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 87.344 |  |
| J1 |  | 87.560 |  |
| J2 |  | 87.319 |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 69.995 |  |
| J1 |  | 69.746 |  |
| J2 |  | 71.283 |  |

## Step VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 90.108 |  |
| J1 |  | 90.149 |  |
| J2 |  | 90.034 |  |

## Prefix VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 89.477 |  |
| J1 |  | 88.718 |  |
| J2 |  | 88.756 |  |

## Step VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 93.483 |  |
| J1 |  | 93.359 |  |
| J2 |  | 93.319 |  |

## Prefix VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 94.459 |  |
| J1 |  | 93.586 |  |
| J2 |  | 93.818 |  |

## Step VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 87.083 |  |
| J1 |  | 87.272 |  |
| J2 |  | 87.090 |  |

## Prefix VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 66.452 |  |
| J1 |  | 66.224 |  |
| J2 |  | 65.363 |  |

## Selected Step depth / event depth / epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3 |  | 47 / 47 / 8 |  |
| J1 |  | 47 / 47 / 6 |  |
| J2 |  | 47 / 47 / 8 |  |
