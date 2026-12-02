Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Each accepted domain has64 independent candidates and one frozen selected TEST.

# g1 U/R pairwise ranking

## Motivation

Test whether directly ranking unresolved versus corrected events improves held-out recovery discrimination. This is a loss-only change to previous-state-conditioned Simple Streaming; it does not assume that ranking prevents overfitting.

| Configuration | Forward | Auxiliary objective | Status |
|---|---|---|---|
| Previous-state control | Unchanged own detached previous Prefix, first0 | None; saved accepted reference only | Accepted Logic/Fact |
| G1PairRank | Identical Step, cloned g0/g1, fixed exponential e/c | Mean softplus(s_R-s_U), lambda1 | COMPLETE_INDEPENDENT_CPU_ACCEPTED |

Eligible positions have immediately previous ORIGINAL valid Prefix1 and current Step0. U has current Prefix1; R current Prefix0. Missing previous labels are excluded, never replaced by previous retained labels. Pair every eligible U with every eligible R inside the original shuffled256position batch, average over pairs. Empty U or R gives differentiable zero. s is the direct continuation logit, with no sigmoid/logit round trip. No extra BCE, class weights, pair sampling, family matching or new parameters. Auxiliary gradients update g1 only. Labels select training positions, never forward states.

| Training parameter | Setting |
|---|---|
| Model/data | Frozen Qwen, corrected question-family Random622 seed43, unchanged IDs/labels |
| Domains/layers | Logic and Factuality,64 independent layers each |
| Batch |256 positions, unchanged shuffle and seed42 |
| Optimizer |Adam lr.001 weight_decay.0001 |
| Budget |max100epochs, patience10 |
| Selection |Joint VAL mean Step/Prefix AUROC, then AP, then lower marginal BCE |
| TEST |Selected frozen model once/domain; accept saved metrics/IDs/labels/coverage |
| RunPod |Two4090 initially; independent measured safe layer concurrency and automatic refill; full-state resumes; delete cards when finished |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---|---|---|---|---|
| Streaming |79.75| |89.22|92.27|88.55|
| Best baseline |79.75|86.34|90.28|92.27|88.55|
| Fixed exponential |79.53|85.35|90.44|93.52|90.19|
| Previous-state control |79.85| |91.19|93.52|90.36|
| G1PairRank |  |  | 90.66 |  | 90.32 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---|---|---|---|---|
| Streaming |67.72| |83.96|91.64|88.89|
| Best baseline |67.72|73.98|83.96|91.64|89.05|
| Fixed exponential |61.34|76.35|84.04|90.78|89.00|
| Previous-state control |61.61| |84.88|90.49|89.77|
| G1PairRank |  |  | 84.06 |  | 89.30 |

Controls are saved references, not retrained. Target one hour, disclose actual deadline risk. Main framework page unchanged. No raw samples/features/weights published.
