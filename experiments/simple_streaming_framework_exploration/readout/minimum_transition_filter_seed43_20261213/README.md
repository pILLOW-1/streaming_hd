# Minimum-transition error memory

Use only archived Step and Prefix probabilities. Allocate as much conditional unresolved mass as possible to persistence. Correction and re-entry account only for the net flow, so they never both move positive mass in one update. No access to event-head logits.

Estimate new-error and unresolved probabilities separately, then reconcile their order only if the former exceeds the latter. This tests whether propagation of Step revisions into Prefix creates the pre-error losses.

| Variant | Reconciliation |
|---|---|
| Step | Raise the unresolved score to the new-error score when necessary |
| Even | Pool conflicting logits equally |
| State | Cap Step at the unresolved probability |
| Share | Apply the Step increment to the new-error share of unresolved mass |
| Coupled | Allow past peak Prefix to scale the Step change entering Prefix, then cap Step |

| Setting | Value |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, WD layers 48, 47 and 47 |
| Inputs | Frozen WD and K1 scores, ordered retained_original_step_ids only, labels as targets only |
| Training | Interaction offset from five-fold TRAIN predictions, logistic ridge 100. Quarter, Half, Peak and Full scale the offset by 0.25, 0.5, half the previous peak Prefix and 1 |
| Science controls | T2 replaces the event offset with earlier temporal and energy revision. Full or peak-scaled Step with coupled projection |
| Evaluation | Exploratory VAL only, paired trajectory jackknife. No TEST or detector replay |

Status: screening complete. [Validation results](result/RESULTS.md)
