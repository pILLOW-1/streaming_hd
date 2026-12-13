# Lagged state innovations

Do changes in the hidden state reveal a change of label? Regress on the difference of two standardized hidden states within a retained trajectory. At inference, use only past and current features. Missing lags yield zero adjustment.

| Configuration | Targets |
|---|---|
| Level | Current Step or Prefix |
| Delta | Current label minus label at the lag |
| Prior Within and Balanced | Separate Logic VAL follow-up of the earlier question-centered directions |

| Setting | Value |
|---|---|
| Lags | 1, 4 and 16 retained steps |
| Layers | Qwen Logic 48, Fact 47, Science 47, independent |
| Training | Same three TRAIN audits, seeds 4317 to 4319. Ridge at mean diagonal. Step logit multiplier 0.6 and conditional carry multiplier 0.35, fitted on current Step-negative targets for carry |
| History | Original retained IDs only. Labels as targets only. Separate directional evaluations use WD as reference |
| Gates | Step mean at least +0.30 pp and overall positive in every split with positive mean post. Carry requires positive overall mean, pre at least -0.2, post and U/R both at least +0.5 on average and post positive each split |
| Evaluation | Lags evaluated only within TRAIN. Previously qualified within-question arms on Logic VAL only. No TEST |

Status: complete. [TRAIN audit](result/RESULTS.md)
