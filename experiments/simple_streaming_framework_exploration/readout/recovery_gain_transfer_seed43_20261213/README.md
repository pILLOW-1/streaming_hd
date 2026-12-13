# Do the separate TRAIN gains transfer?

Logic improved both overall scores in the stronger-penalty arm. Science improved Step consistently but lost Prefix. Assess the Step component separately with unchanged Prefix and with the previously examined Guard. Fact had no qualifying component.

| Configuration | Scope |
|---|---|
| Both10 | Logic only, both learned readouts |
| Step01 | Science only, Step capped by frozen Prefix |
| GuardStep01 | Science only, Step capped by Guard Prefix |

| Setting | Value |
|---|---|
| Model | Independent Qwen WD, original VAL depths 48 and 47 |
| Training | Fit on all available five-fold TRAIN predictions. Offset logistic regression, six Newton iterations, penalty 0.1 Logic and 0.01 Science |
| History | Retained IDs only in order. Label values used as targets only |
| Evaluation | Reused exploratory VAL, previous Guard chosen using VAL. No TEST. Original joint gate still applies to any formal promotion |

Status: complete. [VAL results](result/RESULTS.md)
