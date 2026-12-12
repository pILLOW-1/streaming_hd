# Updating the error state with current observations

Can the current step revise the balance between active, recovered and never-erroneous histories? Predict a and b, the active and recovered masses after the original correction and re-entry transitions conditional on no new error. Multiply these by E and F and normalize with Z = 1 + a(E-1) + b(F-1). The next active and recovered masses are q + (1-q)aE/Z and (1-q)bF/Z.

| Configuration | Observation multipliers |
|---|---|
| Reference | Archived current-step detector |
| Active | Learn E, keep F at one |
| Dual | Learn E and F independently |

| Parameter | Value |
|---|---|
| Detector | Independent Qwen model per domain, split 43 and seed 42 |
| Frozen Step / trainable event depths | Logic 48 / 48, Fact 47 / 47, Science 47 / 32 |
| Evidence | Linear log score u mapped to exp(4 tanh(u/4)). Start at zero log score |
| Objective | Prefix BCE plus constant frozen Step BCE, stop gradient through q |
| Training | Whole trajectories targeting 256 positions. Adam 0.001, WD 0.01, patience 10, at most 100 epochs |
| Selection | Prefer Prefix overall and post gains with pre decline within 1 pp. Rank by overall plus half post. Fallback to mean AUROC, AP and lower BCE |

Use only ordered retained IDs, original generator context and labels as targets. Reuse archived Step predictions on VAL. No TEST. Compare changes to published gaps only as a sensitivity check.

Logic dual failed its probability check at epoch 5 and resumed from epoch 4 with stable.py. The algebraically equivalent implementation carries clean mass explicitly and passed a 512-step stress test and gradient comparison. The selected Logic dual checkpoint predates recovery. Treat this variant as numerically fragile.
