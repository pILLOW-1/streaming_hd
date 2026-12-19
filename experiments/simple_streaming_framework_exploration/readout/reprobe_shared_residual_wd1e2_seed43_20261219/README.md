# Shared ReProbe residual on Qwen

Test whether step-local contextual evidence complements the Exp-3 representation for all three predictions.

| Configuration | Feature | Heads |
|---|---|---|
| RPResidual | Exp-3 plus a zero-initialized bias-free projection of the 512-d ReProbe masked mean into 5120 dimensions | Independent linear Step, correction, re-entry |

| Parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Seeds | Split 43, training 42 |
| Encoder | Baseline projection 5120 to 1024 to 512, one bidirectional step-local Transformer, 16 heads, dropout 0.1 |
| Fit | All detector parameters from scratch per domain. Frozen generator. Adam, LR 0.001, WD 0.01 |
| Batches | Whole shuffled trajectories to at least 256 positions |
| Objective | Step and Prefix BCE. Detached Step probability in recurrence. Both tasks train the shared residual. |
| Selection | Joint mean VAL AUROC, AP, lower BCE. Maximum 100 epochs, patience 10. |

Only ordered retained_original_step_ids contribute on all splits, with original generator context and IDs. Labels are targets and evaluation strata only. Evaluate each frozen winner once on TEST. Additional inference replay waived by user instruction.

Status: 3/3 verified. Archived WD serves as reference.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| ReProbe + frozen WD events | 91.563 | 88.944 | 88.676 |
| RPResidual | 91.535 | 90.251 | 87.083 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| ReProbe + frozen WD events | 86.042 | 89.225 | 78.313 |
| RPResidual | 86.289 | 90.164 | 74.609 |
