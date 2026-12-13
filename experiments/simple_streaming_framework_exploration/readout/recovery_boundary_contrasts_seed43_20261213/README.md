# Does the score change at recovery?

Fit signed label changes between two retained positions to hidden-state differences. Weight flips and stable pairs equally. For conditional persistence, fit only pairs after an earlier error with Step-negative targets at both ends. Step uses all pairs. No eligibility label enters prediction.

| Variant | Change used as logit evidence |
|---|---|
| Pulse1 | Adjacent retained positions |
| Trace1 | Causal accumulation of Pulse1 with retention 0.8 |
| Pulse4 | Four positions apart |
| Trace4 | Causal accumulation of Pulse4 with retention 0.8, divided by four |

| Setting | Value |
|---|---|
| Qwen | Independent Logic 48, Fact 47 and Science 47. Fixed prior VAL depths |
| Inputs | Ordered retained_original_step_ids only. TRAIN mean and standard deviation, clip to 5 |
| Training | Ridge with mean diagonal penalty. Separate Step and conditional persistence changes as above. Divide differences by fit score SD, clip after accumulation to 3. Scale logit increments by 0.6 and 0.35 respectively |
| Audit | Seeds 4317 to 4319, existing grouped 60/20/20 TRAIN audits. Held-out groups may overlap between repetitions. No VAL or TEST evaluation |
| Step gate | All positive overall, mean at least +0.30 pp, mean post positive |
| Carry gate | Mean overall positive and pre at least -0.2 pp, post positive each time, mean post and cross-trajectory U/R both at least +0.5 pp |

Status: complete. [TRAIN audit](result/RESULTS.md)
