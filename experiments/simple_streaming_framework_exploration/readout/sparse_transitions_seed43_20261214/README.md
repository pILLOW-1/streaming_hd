# Sparse state changes on saved Qwen predictions

Can suppressing weak transitions preserve decisive events?

| Arm | Operation |
|---|---|
| WD | Frozen current-step WD 0.01 |
| E1 | Binary correction in the original filter |
| E2 | Binary correction and re-entry |
| E3 | Threshold all three events. Write q on new error, 1-rho on correction, eta on re-entry. Otherwise hold. |

| Training parameter | Setting |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 |
| Training | None. Saved Step predictions unchanged. |
| Thresholds | 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9. Strict greater than. |
| Selection | Max Prefix AUROC on two VAL folds, apply to the held-out trajectory fold. Rotate three times independently per domain. |
| Evaluation | Pooled out-of-fold VAL conditional on the original WD layer choice. Report full VAL threshold fits separately. No TEST event scores available. Replay waived. |
| History | Retained original step IDs only. Labels used only for threshold selection and evaluation. |

Recover eta algebraically from the saved marginals and rho. Use zero when the denominator is below 1e-5 and check sensitivity to one with fixed thresholds. E3 gives new error priority and may score below Step. No original model execution.

Status 3/3 VAL diagnostics verified. [Results](result/RESULTS.md)
