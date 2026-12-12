# Qwen | Equilibrium-preserving filter

Does reversing the ordering of prior state probabilities damage Prefix ranking? Hold the new-error score, total error-history mass and equilibrium share eta / (rho + eta) fixed. Replace the slope a = 1 - rho - eta by b through a common multiplier (1 - b) / (rho + eta) on both rates.

| Configuration | b |
|---|---|
| Reference | a |
| Clip | max(a, 0) |
| Reflect | absolute value of a |
| Equilibrium | 0 |

| Training parameter | Value |
|---|---|
| Detector | Frozen current-step heads, stop-gradient, trajectory batch, WD 0.01 |
| Seeds | Split 43, training 42 |
| Updates | None |
| History | Ordered retained_original_step_ids only, original generator text, labels as targets only |

Fixed VAL diagnostics, no selection or TEST. Reconstruct re-entry from archived probabilities where (1-q) times prior recovered mass reaches 0.001. Else copy the reference output. Leave zero total rates untouched. Report paired approximate 95% intervals from AUROC influence functions clustered by trajectory, conditional on frozen scores. Reused VAL, no multiplicity adjustment. Verified VAL only. [Results](result/RESULTS.md).
