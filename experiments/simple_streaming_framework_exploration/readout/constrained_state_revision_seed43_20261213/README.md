# Constrained error-state revision

Can new-error ranking improve without undoing recovery? Estimate new-error probability and unresolved mass separately. Reconcile the two so that every new error remains unresolved at its introduction.

| Domain | Frozen choice | Revision |
|---|---|---|
| Logic | ZeroCoupled | Preserve WD carry. Couple the Step change to previous peak Prefix, cap Step at the result |
| Fact | FullEven | Minimum transition duration adjustment. Pool conflicting logits equally |
| Science | T2Full | Temporal and energy adjustment. Couple the Step change to previous peak Prefix, cap Step at the result |

| Setting | Value |
|---|---|
| Selection | Exploratory VAL selection before the frozen evaluation. Logic prioritizes preserving pre-error performance. Fact and Science prioritize Prefix with positive Step, post and cross-trajectory U/R changes and at most 0.2 pp pre loss. Different configurations by domain |
| Layer | WD selected layers 48, 47 and 47 in the order above |
| Step | TRAIN K1 ridge at 1, 1 and 10 times average variance, logit scale 0.6 |
| Fact | Five-fold TRAIN scores, 4 duration bins per state, 14 covariates and conditional offset ridge 100 |
| Science | T2 depth-two residual trees trained on saved TRAIN holdouts, 40 rounds, rate 0.1. Energy correction from five-fold TRAIN residuals, time constant 8 and scale 0.25 |
| History | Only ordered retained_original_step_ids, original text frozen. Label values used as targets only |
| Protocol | Reuse saved WD probabilities. One evaluation of the new readout per domain. Independent saved prediction ID, coverage, label and AUROC checks. Extra replay waived. Previously inspected benchmark, not an untouched replication |

The original launch stopped at an empty marker before computing any new scores. The corrected worker imports JSON and supplies a neutral unused array for the minimum-flow routine. All three launches were checked for that exact failure before restart. The saved output for each selected readout was evaluated once.

Status: frozen TEST complete and checked from saved predictions. [Results](result/RESULTS.md)
