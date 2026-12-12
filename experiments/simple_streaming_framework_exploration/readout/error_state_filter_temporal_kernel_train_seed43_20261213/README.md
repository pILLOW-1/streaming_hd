# Temporal kernel and trajectory weighting

The previous recursive representation was sensitive to a few long trajectories. Test whether reducing the influence of distant steps or long samples during optimization improves generalization. Only ordered retained steps enter each independent detector. Text is frozen and labels are targets only.

| Configuration | Representation | Training weight |
|---|---|---|
| Base | Exponential step | One |
| Balanced | Exponential step | Length adjustment |
| Recent | Add change in absolute residual | One |
| Both | Add change in absolute residual | Length adjustment |

| Parameter | Value |
|---|---|
| History | Fit-only coordinate z scores clipped to 4. Linear kernel divided by feature width times exp(-lag/8), ridge 0.25. Subtract the absolute input from the absolute innovation and multiply by the median fit standard deviation. First step zero |
| Weight | Square root of median fit length divided by trajectory length, clipped to [0.25,2] and normalized to unit mean over fit steps. Original batch denominator. No length input to the detector |
| Training | Seed 42, Adam 0.001, WD 0.01. Whole trajectory batches targeting 256 positions. Marginal BCE with Step detached from Prefix. Logic L48, Fact and Science L47 |
| Evaluation | TRAIN question family partitions 4317 to 4319. Fit 60%, select 20% by sum of both AUROCs over 20 epochs, audit 20% with original unweighted metrics. No official VAL or TEST. Folds may overlap across repeats |

Three repeated TRAIN screens per domain verified. [Results](result/RESULTS.md).
