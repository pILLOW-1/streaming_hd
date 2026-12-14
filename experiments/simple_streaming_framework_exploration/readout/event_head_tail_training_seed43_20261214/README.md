# Training correction and re-entry heads on confusing stable steps

Fit two separate event classifiers. Freeze Step, the selected layer, and the probability recursion. Ask if ranking positives above high-scoring stable negatives improves recall at low false positive rates.

| Arm | Inputs | Loss |
|---|---|---|
| WD | Saved current step filter | Original |
| direct | Current pool | Event BCE |
| hard | Current pool | Event BCE plus 0.1 pair loss |
| pair_direct | Previous and current pools | Event BCE |
| pair_hard | Previous and current pools | Event BCE plus 0.1 pair loss |

| Parameter | Value |
|---|---|
| Qwen | Independent Logic 48, Fact 47, Science 47. Original text, only ordered retained_original_step_ids, no gold history inputs |
| Event rows | Step negative. Previous Prefix positive for correction, previously recovered for re-entry. Targets are negative and positive current Prefix respectively |
| Features | Exponential pool, centered on training fit rows, unit length times 32. Pair divided by sqrt(2), missing previous vector zero |
| Fit | Independent linear logits. Seed 42, Adam 0.001, WD 0.01 except intercept. Event batches of 512, top 10 percent negatives per batch vs every positive by softplus |
| Selection | Seed 43, reserve 20 percent of TRAIN trajectories, maximize event AUROC separately, patience 6 of 40 epochs. VAL diagnostic only. No TEST or replay |
| Primary | Hard vs direct on event recall at 1 and 5 percent FPR, plus resulting Prefix AUROC vs WD. No threshold tuning |
| Reference | Saved WD re-entry inferred from marginal recurrence where coefficient exceeds 1e-9, zero otherwise |
| Status | VAL complete. No TEST |

[Results](result/README.md)

Current-only hard negatives improved mean post AUROC by 1.03 pp over direct training but remained 0.11 pp below WD. The gain in overall Prefix vs WD came primarily from pre-error separation. Direct supervision improved mean re-entry recall at 1 percent FPR. Aggregate validation only, no promotion. The worker uses the private retained-token loader and the report verifies the WD reference against pinned private archives.
