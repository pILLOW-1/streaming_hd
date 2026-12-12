# Independent layer selection for the multi-onset episode filter on Qwen

Retain the distribution over possible starts of the current uninterrupted error state. Learn the relationship of a candidate start to the current step. It does not identify multiple semantic errors within an interval.

| Configuration | Readout |
|---|---|
| Reference | Archived current-step filter with WD 0.01 |
| Episode | Previous mass per start, separate correction probability per start, inherited evidence adjustment to Step |

| Parameter | Setting |
|---|---|
| Search | 64 layers per domain, reuse identical pilot layers Logic 48, Fact 47, Science 47 |
| Key and query | Independent linear projections to width 32 |
| Pair score | Scaled dot product plus current linear score and five distance biases |
| Correction | Subtract alpha times pair logit from the original correction logit |
| Step | Subtract gamma times detached expected persistence from the original Step logit |
| Initialization | All weights from scratch. Alpha and gamma start at zero |
| Auxiliary supervision | BCE over later steps for each gold onset, then mean over eligible onsets in the batch |
| Total loss | Step BCE + Prefix BCE + auxiliary BCE. Detach Step inside transitions |
| Optimizer | Adam 0.001, weight decay 0.01, seed 42, split 43 |
| Batch | Whole trajectories targeting 256 retained steps |
| Selection | Mean VAL Step and Prefix AUROC, then AP, then lower BCE. Patience 10, maximum 100 epochs |

Only ordered retained steps enter detector history. Original text remains in the frozen generator. Gold labels only define training targets and evaluation. No oracle starts in inference. No TEST.

The revised exploratory screen allows each pre AUROC to fall by at most 1 pp and prioritizes large gains in both post and overall AUROC. The original epoch selection remains unchanged. The targets are 1 pp above the best baseline for Step and a provisional 3 pp for Prefix. Comparing VAL changes to the remaining published gaps is a sensitivity check only.

All 192 VAL candidates verified from saved predictions. [Results](result/RESULTS.md). TEST remains untouched.
