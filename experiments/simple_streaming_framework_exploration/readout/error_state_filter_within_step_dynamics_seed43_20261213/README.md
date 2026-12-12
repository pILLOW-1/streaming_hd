# Within-step dynamics on Qwen

Test whether the direction of a step or its token variability adds information about remaining errors. One independent detector per domain. The original generator text is frozen. Only ordered retained_original_step_ids enter the detector. Labels are targets only.

| Configuration | Extra input to the three heads |
|---|---|
| WD | Archived current-step heads |
| E1 | Last quarter mean minus first quarter mean |
| E2 | Token standard deviation, by coordinate |
| E3 | Both |

| Parameter | Setting |
|---|---|
| Depth | Prior WD choice, Logic 48, Factuality and Science 47 |
| Features | Original exponential pool plus extra features centered and scaled on TRAIN, clipped at 4 then multiplied by half the median pooled coordinate standard deviation |
| Training | Split 43, training 42, extra weights initially zero, Adam 0.001, weight decay 0.01, trajectory batches targeting 256 positions |
| Objective | Step + Prefix BCE, detached Step in state updates |
| Selection | VAL sum AUROC, then sum AP and Prefix log likelihood. Limit 100 epochs, patience 10. No TEST or model replay |

Verified domains include Math, Multi-hop, Logic, Factuality, Science. [Results](result/RESULTS.md).
