# Does stronger Step evidence help post-error separation?

The current-channel Step readout selected the upper strength in each domain. Measure where stronger intervention starts costing more pre-error ranking than it gains on post-error examples. This is a sensitivity analysis, not a new TEST selection.

| Arm | Multiplier of the saved Step logit increment |
|---|---|
| S0 | 0 |
| S1 | 1 |
| S1.5 | 1.5 |
| S2 | 2 |
| S3 | 3 |
| S4 | 4 |
| S6 | 6 |

| Setting | Value |
|---|---|
| Input | Saved Qwen scores from separately trained domain detectors, retained steps only. Labels only as evaluation targets. |
| Conditional state | WD in Logic and Fact. Earlier T2 with energy residual in Science. |
| Scaling | Log-odds difference between the selected ridge update and base Step, preserving exact endpoints. |
| Evaluation | Paired trajectory deletion on VAL, unadjusted for selection. No new inference or TEST. |

Status: screening complete. [Validation results](result/RESULTS.md)
