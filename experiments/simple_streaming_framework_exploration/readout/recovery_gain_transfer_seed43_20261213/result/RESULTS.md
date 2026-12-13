# Qwen VAL changes from WD

AUROC differences in pp. Each cell shows overall / pre / post. Each domain uses only its own previous predictions. No TEST evaluation.

## Step

| Configuration | Logic | Science |
|---|---:|---:|
| Both10 | -0.082 / -0.204 / +0.323 |  |
| Step01 |  | -0.182 / -0.698 / -0.070 |
| GuardStep01 |  | -0.181 / -0.672 / -0.075 |

## Prefix

| Configuration | Logic | Science |
|---|---:|---:|
| Both10 | -0.040 / -0.065 / +0.106 |  |
| Step01 |  | +0.000 / +0.000 / +0.000 |
| GuardStep01 |  | +0.266 / +0.432 / +0.178 |

## Cross-trajectory unresolved vs recovered

| Configuration | Logic | Science |
|---|---:|---:|
| Both10 | +0.116 |  |
| Step01 |  | +0.000 |
| GuardStep01 |  | +0.221 |

