# Conditional state evidence beyond history

Regress the prior learned proposal log odds on earlier detector outputs, then ask whether only the unexplained part helps. Estimate coefficients on TRAIN out-of-fold rows in each domain. At inference all memories use retained original steps and model predictions only. Generator text is unchanged.

| Configuration | State correction |
|---|---|
| WD | Original reference |
| Base | Write fraction 0.25 plus half the absolute change in conditional active share |
| Within | Base plus quarter log odds deviation from history-weighted exponential average |
| PastOnly | Subtract only the quarter historical average |
| Center | Half proposal log odds minus half TRAIN mean |
| Prior | Half predicted historical component minus half TRAIN mean |
| Evidence | Half residual |
| Opposite | Negative half residual |
| EvidenceFull | Full residual |
| RelativeEvidence | Half residual, write fraction equals absolute share change |
| Direct | Tilt Base output odds by half residual, floor at Step |
| Fast | Half residual with immediate replacement |
| StepOnly | Archived ridge Step and WD Prefix floor |
| StepRelative | Ridge Step and absolute share change write, no residual |
| StepEvidence | Ridge Step and Evidence |

| Training parameter | Value |
|---|---|
| Model | Qwen WD 0.01 fixed per domain. Five-fold TRAIN OOF, split43. No shared domain fitting |
| Targets | Earlier error and no current Step error define TRAIN risk set. Current Prefix target. Logistic proposal ridge 20, history ridge 10. No label features |
| Readout | Tilt active odds within prior history mass. Residual clipped to two. Within decay 0.75 with one zero-logit observation. Ridge Step revisions affect final readout only |
| Evaluation | VAL only. Prioritize joint overall gains, then pre/post and transition diagnosis. Math and Multi-hop fixed arms only, TRAIN unavailable. No TEST |
| Status | 5 domains with fixed controls, trained rows only where TRAIN available. VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Base | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Within | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| PastOnly | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Center | 94.423 | 90.108 | 84.354 |  |  |
| Prior | 94.423 | 90.108 | 84.354 |  |  |
| Evidence | 94.423 | 90.108 | 84.354 |  |  |
| Opposite | 94.423 | 90.108 | 84.354 |  |  |
| EvidenceFull | 94.423 | 90.108 | 84.354 |  |  |
| RelativeEvidence | 94.423 | 90.108 | 84.354 |  |  |
| Direct | 94.423 | 90.108 | 84.354 |  |  |
| Fast | 94.423 | 90.108 | 84.354 |  |  |
| StepOnly | 94.891 | 90.155 | 84.666 |  |  |
| StepRelative | 94.891 | 90.155 | 84.666 |  |  |
| StepEvidence | 94.891 | 90.155 | 84.666 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Base | 86.993 | 89.132 | 75.399 | 68.795 | 92.822 |
| Within | 87.021 | 89.095 | 75.253 | 68.737 | 92.787 |
| PastOnly | 86.907 | 89.177 | 75.522 | 68.583 | 92.867 |
| Center | 87.155 | 89.014 | 75.449 |  |  |
| Prior | 87.080 | 89.014 | 75.619 |  |  |
| Evidence | 87.073 | 89.129 | 75.207 |  |  |
| Opposite | 86.907 | 89.128 | 75.595 |  |  |
| EvidenceFull | 87.144 | 89.126 | 75.022 |  |  |
| RelativeEvidence | 86.981 | 89.136 | 76.130 |  |  |
| Direct | 87.095 | 89.106 | 75.073 |  |  |
| Fast | 86.709 | 88.907 | 73.742 |  |  |
| StepOnly | 86.683 | 88.691 | 74.062 |  |  |
| StepRelative | 86.951 | 89.068 | 76.222 |  |  |
| StepEvidence | 87.057 | 88.974 | 75.199 |  |  |
