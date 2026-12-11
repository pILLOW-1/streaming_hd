# DS and Gemma: current-step error-state filter, Adam weight decay 0.01

Each model/domain is independently fit. This extension preserves the original three current-step linear sigmoid heads, stop-gradient q in both transitions, full-trajectory gradients through p/omega, and marginal Step + Prefix BCE. This is an independent fresh-state run: only Adam weight decay changes from0.0001 to0.01; original checkpoints are retained and never resumed into this configuration.

| Setting | Value |
|---|---|
| Step input | Native-source FP32 step_exp3, original retained-step IDs |
| Split / initialization seeds | 43 / 42 |
| Independent layers | DS 32; Gemma 60 |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Shuffled complete trajectories, at least 256 supervised positions, overflow and final batch retained |
| Training | Maximum 100 epochs, patience 10 |
| Selection | Joint own-VAL mean AUROC, mean AP, lower marginal BCE |
| TEST | Selected checkpoint once per domain; independent saved-prediction verification, extra model replay waived |

Only independently accepted results appear below; blanks are unfinished. AUROC is reported in percent.

Reference scores use the [canonical seed-43 TEST results](../../../../../../reports/main_result/comparison_random_split_update.md). Best baseline is the highest independently accepted baseline AUROC for that model, domain, and prediction level, including Streaming. Each best score names its method.

## Step TEST AUROC

| Model / configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS / Error-state filter | 85.83 | 87.22 |  | 86.01 | **85.74** |
| DS / Streaming | **85.88** | 87.50 | 90.82 | **87.17** | 84.79 |
| DS / Best baseline | **85.88** (Streaming) | **87.63** (HaMI) | **91.37** (HaMI) | **87.17** (Streaming) | 84.79 (Streaming) |
| Gemma / Error-state filter |  | **84.77** | 88.68 |  | 87.68 |
| Gemma / Streaming | 85.51 | 80.95 | 87.35 | 87.51 | 86.60 |
| Gemma / Best baseline | **86.02** (SAPLMA) | 83.29 (SAPLMA) | **90.35** (HaMI) | **90.45** (HaMI) | **88.11** (HaMI) |

## Prefix TEST AUROC

| Model / configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS / Error-state filter | 89.36 | **92.81** |  | **89.71** | **80.32** |
| DS / Streaming | **89.73** | 92.59 | **94.13** | 86.61 | 76.72 |
| DS / Best baseline | **89.73** (Streaming) | 92.59 (Streaming) | **94.13** (Streaming) | 88.22 (HaMI) | 76.72 (Streaming) |
| Gemma / Error-state filter |  | **80.76** | 82.85 |  | **93.37** |
| Gemma / Streaming | 87.71 | 78.90 | 83.56 | 93.47 | 88.77 |
| Gemma / Best baseline | **88.95** (Global Mean) | 78.95 (Global Mean) | **84.31** (Global Mean) | **94.08** (HaMI) | 90.97 (HaMI) |
