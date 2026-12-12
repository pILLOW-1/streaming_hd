# Separate depths for the Step and transition heads

Can the event heads benefit from a different depth while preserving the Step detector? Each model uses one frozen Step head and two freshly trained event heads. The scalar recurrence retains the Step stop-gradient.

| Configuration | Event input |
|---|---|
| Reference | Archived current-step filter at the selected depth |
| Alternate | One alternative layer |
| Paired | Concatenation of the original and alternative layer at the same retained step |

| Parameter | Value |
|---|---|
| Model | Qwen. Logic, Fact and Science trained independently |
| Split and training seeds | 43 and 42 |
| Step layer | Logic 48, Fact 47, Science 47 |
| Science event depth | 32 from the prior Prefix-only episode comparison |
| Logic and Fact event depth | Select from 63 other layers using archived VAL conditional risk |
| Loss | Step BCE is constant. Optimize Prefix BCE |
| Optimizer | Adam 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained steps |
| Epoch selection | Prefer improved Prefix overall and post, pre loss at most 1 pp, unchanged Step. Rank by overall plus half post. Fallback to mean AUROC, then AP and lower BCE. Patience 10, maximum 100 epochs |

For the depth screen combine archived Step q with conditional history risk k of each alternative as q + (1-q) k. Use k = 0 at saturated alternative q = 1. Prefer pre loss within 1 pp, then rank by Prefix overall plus half post. This proxy only chooses a depth. Final VAL results use refitted event heads and their own recurrent states. Use saved VAL Step scores and the original Step weights on TRAIN. Ordered retained original IDs only. The frozen generator retains original text. Labels are targets only.

All six independent fits verified on VAL. [Results](result/RESULTS.md).
