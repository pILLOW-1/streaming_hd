# Science event interventions
Identify where the frozen WD filter loses post-error separation. Offline interventions and prediction-only scaling. No detector training or TEST.
| Arm | Intervention |
|---|---|
| WD | Unmodified |
| hits | Set the true event head to one at event steps |
| stable | Set the eligible head to zero on unchanged states |
| both | Apply both interventions |
| early or late | Replace correction on run length one or longer |

| Parameter | Setting |
|---|---|
| Scope | Qwen Science VAL split 43. Fixed layer 47, retained original IDs only |
| Eligibility | Previous unresolved or recovered, current Step negative. Target information used only to define offline counterfactuals |
| Fits | None. Reconstruct re-entry from archived marginals and correction, leave the opposite head unchanged |
| Status | VAL diagnostic complete. [Results](result/README.md) |

