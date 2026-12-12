# Token evidence for Step and separate transition heads

Check whether the token-profile Step gains survive when paired with deeper context for recovery. One detector on Qwen Science. Frozen Step from the aligned L47 and L32 profile-change fit, two fresh L32 transition heads. Reuse saved VAL Step scores and compute TRAIN scores from frozen coefficients.

| Configuration | Transition head input |
|---|---|
| Reference | Original current-step WD 0.01 |
| Event | Fixed exponential step pool at layer 32 |
| Residual | Same pool plus the current 79-dimensional token profile with zero initial coefficients |

| Parameter | Setting |
|---|---|
| Seeds | Split 43, training 42 |
| Loss | Prefix BCE, with constant Step BCE and detached Step probability |
| Optimizer | Adam 0.001, weight decay 0.01 |
| Batch | Whole trajectories targeting 256 retained positions |
| Epoch selection | Prefer gains on both overall metrics and Prefix post, Step post loss within 0.05 pp and both pre losses within 1 pp. Rank by Prefix overall plus half post. Fallback mean AUROC, AP and lower BCE. Maximum 100 epochs, patience 10 |

Only ordered retained IDs enter detector history. Generator features reflect original text. Labels are targets only. No TEST.

Both fits verified on VAL. [Results](result/RESULTS.md).
