# State discrimination within and across trajectories

Check whether post-error ranking failures persist within a single trajectory. Compare every positive with every history-positive negative, split by same versus different trajectory. The clean-current subset requires Step zero on both sides. Ties get half credit.

| Configuration | Description |
|---|---|
| Reference | Independent current-step WD 0.01 detector in each domain |
| Half | Subtract 0.5 times the running level times prior peak from both logits |
| Full | Same causal adjustment with coefficient 1 |

| Parameter | Value |
|---|---|
| Split / training seeds | 43 / 42 |
| Source | Hash-checked archived VAL scores with original retained IDs in order |
| Running level | EMA of asinh(8p), update rate 0.15. Peak decays by 0.95. Both start at zero and only use earlier predictions. Enforce Prefix at least Step. |
| Protocol | No training, labels for evaluation only. No TEST, no model replay. Frozen generator retained original text. |

Verified VAL only. [Results](result/RESULTS.md).
