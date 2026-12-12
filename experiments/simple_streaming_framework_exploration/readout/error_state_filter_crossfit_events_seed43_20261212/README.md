# Cross-fitted Step evidence for event training

An overconfident Step detector on TRAIN can hide the false alarms and missed onsets that the event heads encounter at inference. Hold out whole trajectories when producing the Step probabilities used to train the event heads.

| Configuration | Step evidence for fitting the event heads |
|---|---|
| Reference | Archived current-step filter |
| Insample | Fixed full-TRAIN Step head. Reuse the verified Science alternate-depth fit |
| Crossfit | One excluded-fold prediction per TRAIN position |

| Parameter | Setting |
|---|---|
| Model | Qwen. Separate detector per domain |
| Step / event layers | Logic 48 / 48, Fact 47 / 47, Science 47 / 32 |
| Folds | Five by trajectory, permutation seed 43. Auxiliary Step heads trained separately, never averaged |
| Step fitting | BCE with logits, epoch count from the archived Step checkpoint |
| Event fitting | Two fresh linear heads, Prefix BCE with detached fixed Step probabilities |
| Optimization | Adam 0.001, weight decay 0.01, seed 42, trajectory batches targeting 256 retained steps |
| Epoch selection | Up to 100 epochs, patience 10. Prefer Prefix overall and post gains with pre loss within 1 pp. Rank by overall plus half post, fallback to mean AUROC |

The deployed detector uses a single original Step head. Reuse its saved VAL scores for both configurations. History contains only ordered retained steps. Labels supply targets only. The frozen generator retains original text. No TEST.

All six event fits verified, including one archived Science fit on VAL. [Results](result/RESULTS.md).
