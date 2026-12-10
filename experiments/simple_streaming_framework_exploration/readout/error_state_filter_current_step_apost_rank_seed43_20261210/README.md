# Pairwise ranking of the final Prefix probability after errors

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Motivation

Test whether directly ranking all Prefix-positive positions above recovered positions improves held-out Prefix A_post.

| Configuration | Training loss |
|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | Original two marginal BCE terms (accepted comparator) |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) | Same two terms plus mean softplus of negative minus positive final Prefix logit |

## Training and evaluation

| Parameter | Setting |
|---|---|
| Backbone and domains | Frozen Qwen3.8-27B. RunPod covers Logic, Factuality and Science. Math and Multi-hop were outside this sweep. |
| Features and history | Fixed step exponential pooling. Construct each trajectory from ordered retained original step IDs on every split. Label values enter loss and evaluation only. |
| Fit and batch | 64 independent layers per domain. Shuffle complete trajectories, pack until at least 256 retained positions, keeping the last trajectory whole. |
| Pair eligibility | Every current Prefix-positive position versus every currently negative position with a strictly earlier positive Prefix in its own trajectory. Form all cross-products inside each TRAIN batch, including across trajectories. Skip the auxiliary term for empty pools. |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01, training seed 42, split seed 43. |
| Selection | Joint VAL mean Step/Prefix AUROC, then mean AP, then lower mean marginal BCE. Maximum 100 epochs and patience 10. |
| Evaluation | Primary comparison is TEST Prefix A_post. Freeze one selected checkpoint per domain, evaluate TEST once, independently validate saved predictions and report Step/Prefix overall and decomposed AUROC. |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.16 | 91.15 |  | 89.47 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 76.08 | 85.53 |  | 90.02 |
