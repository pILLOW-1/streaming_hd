# Causal covariance filter

Estimate the memory timescale from TRAIN label autocorrelation separately for each Qwen domain. Learn the best linear causal filter under additive noise. Compare the expected gain on unseen question families before using the fixed coefficients with observed scores.

| Model | Input |
|---|---|
| Step | Step history |
| Prefix | Prefix history |
| Joint | Both channels, including past cross-channel correlations |
| Robust | Both channels with correlated observation noise |

| Setting | Value |
|---|---|
| Inputs | Frozen WD VAL scores at prior selected layers. Ordered retained_original_step_ids only. Original generator text. Labels only for estimating TRAIN moments and scoring |
| Estimate | Lags 0 through 16. Each domain independent. Three question-family partitions by SHA256 modulo 3 |
| Noise | One signal variance per channel, independent except Robust with lag correlation 0.7 to the power of lag |
| Gate | Require better expected squared error than current-only shrinkage in each held-out TRAIN partition for the updated channel. Retain original channel otherwise |
| Validation | Exploratory VAL AUROC and decomposition. No TEST inference. Compare against WD and preserve Step <= Prefix |

Status: complete. [VAL results](result/RESULTS.md)
