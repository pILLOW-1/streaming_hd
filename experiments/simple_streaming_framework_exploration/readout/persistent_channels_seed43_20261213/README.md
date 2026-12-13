# Persistent hidden channels after an error

The prototype diagnostic failed to separate old errors from recoveries. Compare instantaneous, persistent and nonlinear evidence with shrinkage. Estimate state scores separately from the Step decision so that a weak state readout cannot degrade Step.

| Configuration | Features |
|---|---|
| WD | Original frozen detector |
| K1 | Current hidden channels |
| K2 | Causal mean of channels, exponential time scales 4 and 32 |
| K3 | K2 over squared centered channel activations |

| Parameter | Setting |
|---|---|
| Model | Qwen, independent per domain. WD selected layers, no layer sweep. |
| Seed | 43, TRAIN audit seeds 4317, 4318 and 4319 |
| Input | Frozen original generator text. Ordered retained_original_step_ids only. Labels only as targets, never in history. |
| Solver | Ridge with mean centered features scaled by TRAIN standard deviation and clipped at 5. Coefficients fit once per split using TRAIN targets. |
| Selection | TRAIN family holdouts compare fixed candidate strengths. Freeze the winning rule before VAL. No new TEST unless validation supports both overall and post-error gains. |
| Protocol | Reuse base audit scores and archived base VAL predictions. No base replay. |

Status: development screening complete. No frozen TEST result. [Development results](result/RESULTS.md)
