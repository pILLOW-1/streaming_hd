# Within-question hidden-state discriminants

Remove stable question effects during fitting. Evaluate the resulting directions directly on the current hidden state. No future steps or labels enter the readout.

| Variant | Fit |
|---|---|
| Global | Center across eligible training positions |
| Within | Center features and targets within each question |
| Balanced | Within with equal total weight per question |
| Change | Difference consecutive eligible positions in each question |
| Energy | Within after squaring standardized channels |

| Setting | Value |
|---|---|
| Qwen | Independent Logic 48, Fact 47 and Science 47. Fixed prior VAL depths |
| Inputs | Ordered retained_original_step_ids only. TRAIN mean and standard deviation, clip to 5 |
| Training | Ridge with mean diagonal penalty. Separate Step on all positions and conditional persistence on Step-negative targets. Scale logit increments by 0.6 and 0.35 respectively |
| Audit | Seeds 4317 to 4319, existing grouped 60/20/20 TRAIN audits. Held-out groups may overlap between repetitions. No VAL or TEST evaluation |
| Step gate | All positive overall, mean at least +0.30 pp, mean post positive |
| Carry gate | Mean overall positive and pre at least -0.2 pp, post positive each time, mean post and cross-trajectory U/R both at least +0.5 pp |

Status: complete. [TRAIN audit](result/RESULTS.md)
