# Qwen grouped TRAIN audit

Average AUROC change in pp against the matched WD checkpoint across three grouped TRAIN audits. Each cell gives overall / pre / post. Each Step and Carry readout is evaluated in isolation. A star denotes passing the corresponding development gate. No VAL or TEST inference.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Energy | +0.103 / +0.048 / +0.332 | +0.103 / -0.092 / +0.312 | +0.152 / -0.236 / +0.244 |
| Angle | +0.159 / +0.078 / +0.457 | +0.104 / -0.127 / +0.352 | +0.135 / -0.665 / +0.321 |
| White | +0.156 / +0.070 / +0.513 | -0.027 / -0.400 / +0.375 | +0.109 / -0.294 / +0.209 |
| Product | +0.109 / +0.135 / +0.047 | -0.766 / -1.055 / -0.430 | -1.341 / -1.948 / -1.202 |
| Transition | -0.052 / -0.157 / +0.297 | -0.372 / -0.665 / -0.052 | -0.460 / -0.796 / -0.374 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Energy | -0.240 / -0.197 / -0.494 | -0.161 / -0.093 / -0.569 | -0.385 / -0.396 / -0.415 |
| Angle | -0.112 / -0.070 / -0.404 | -0.150 / -0.079 / -0.575 | -0.479 / -0.466 / -0.539 |
| White | +0.022 / +0.019 / +0.103 | -0.124 / -0.079 / -0.408 | -0.172 / -0.197 / -0.161 |
| Product | -0.008 / +0.009 / -0.118 | -0.147 / -0.076 / -0.580 | -0.448 / -0.359 / -0.552 |
| Transition | -0.221 / -0.166 / -0.581 | -0.107 / -0.030 / -0.567 | -0.436 / -0.482 / -0.460 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Energy | -0.422 | -0.380 | -0.363 |
| Angle | -0.409 | -0.399 | -0.503 |
| White | +0.126 | -0.224 | -0.139 |
| Product | -0.103 | -0.571 | -0.529 |
| Transition | -0.530 | -0.380 | -0.412 |

