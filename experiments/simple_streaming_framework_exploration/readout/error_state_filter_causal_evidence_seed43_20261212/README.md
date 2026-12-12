# Independent causal evidence updates

Separate a new error from the continuation of a previous error. Each Qwen domain uses its own frozen current-step WD 0.01 filter. Use only its own saved VAL scores, in retained original step order. No generation, no new training, no TEST. Labels enter evaluation only.

| Configuration | Causal signal |
|---|---|
| Reference | Original Step and Prefix |
| 0 | Conditional persistence minus previous Prefix after transformation |
| 1 | Previous Prefix |
| 2 | Past Prefix exponential mean, rate 0.15 |
| 3 | Decayed past Step maximum, decay 0.94 |
| 4 | Conditional persistence minus past Prefix mean after transformation |

| Parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Inherited optimization | Adam 0.001, weight decay 0.01, trajectory batches targeting 256 steps |
| Input | Step q, Prefix p, conditional persistence (p-q)/(1-q) |
| Adjustment | Add -1, -0.5, 0.5 or 1 times the transformed signal to the original logit. Transform each probability by asinh(8x) |
| Screening | Per head preserve pre-error AUROC and increase post-error AUROC, then maximize VAL AUROC. Marginal rankings only. |
| Goal | Each domain and task at least 2 pp above its strongest completed baseline on TEST. VAL cannot establish success. |

VAL screening complete. The Step constraint failed on four domains. No model replay, waived by user. [Results](result/RESULTS.md)
