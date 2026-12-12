# Do the two event heads detect transitions?

Use saved Qwen WD 0.01 validation scores. Measure recovery where the previous retained Prefix is positive and Step is negative. Measure re-entry when the previous Prefix is negative, there is earlier positive history, and Step is negative. Labels only define evaluation groups. For re-entry, recover eta from the archived marginal update by subtracting new and continuing error mass and dividing by the prior recovered mass times one minus Step probability. Compare against the original marginal score change on exactly the same positions.

| Configuration | Correction exponent | Re-entry exponent |
|---|---:|---:|
| Reference | 1 | 1 |
| Slow | 0.25 | 0.25 |
| Repair | 1 | 0.25 |
| Return | 0.25 | 1 |
| Fast | 2 | 2 |

| Parameter | Setting |
|---|---|
| Hazard transform | One minus survival raised to the listed exponent |
| Numerical guard | Denominator at least 0.001. Revert to the original marginal at other steps. Require reference rollout error below 1e-5. |
| Inputs | Ordered retained step IDs and original frozen scores for each independent detector. Split seed 43, training seed 42. |
| Protocol | VAL only, no fitting, no inference replay, no TEST. Step unchanged. Fixed exponents with no per-domain tuning. |

Verified VAL only. [Results](result/RESULTS.md).
