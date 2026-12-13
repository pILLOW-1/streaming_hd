# Isolate old-error evidence and measure trajectory sensitivity

Use existing VAL predictions only to separate the effects of new-error and persistence readouts. The diagnostic asks whether gains survive exclusion of influential trajectories.

| Configuration | Conditional probability |
|---|---|
| B | WD in Logic and Fact, prior T2 in Science |
| Recent | Half-strength recent hidden residual |
| Change | Half-strength hidden innovation residual |
| Energy | Half-strength squared activation residual |
| Quarter | Recent in Fact, innovation in Logic, energy plus T2 in Science |

| Setting | Value |
|---|---|
| Step | Original WD or independent ridge adjustment, reported separately |
| Scope | Qwen retained positions only, labels only as targets. No new fit or model inference. No TEST. |
| Statistic | Paired trajectory deletion on VAL, all positives and pre or post negatives. Report 95% normal jackknife intervals as exploratory only. |
| Inputs | Frozen per-domain scores only. The recovery of conditional probabilities from rounded marginals is checked against stored metrics. No cross-domain fitting. |

Status: screening complete. [Validation results](result/RESULTS.md)
