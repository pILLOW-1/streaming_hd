# Fixed Prefix correction probes: stronger weight decay under Simple Adam

Test whether stronger regularization improves correction-versus-continuation generalization using fixed causal Prefix c_t. The direct human cancelled learnable pooling; no learnable aggregation arm is run.

| Configuration | Representation | Adam weight_decay |
|---|---|---:|
| WD1e-4 | Fixed exponential c_t |1e-4|
| WD1e-3 | Fixed exponential c_t |1e-3|
| WD1e-2 | Fixed exponential c_t |1e-2|

Frozen Qwen c layers: Logic1, Factuality39, Science29, reused from the previous VAL-selected correction probes. Prefix includes all causal reasoning tokens through the current Step endpoint, exp(.003*j) weighting; no PCA or normalization. This is a binary correction diagnosis, not the full Step/Prefix three-state detector.

| Training parameter | Value |
|---|---|
| Eligibility/positive | Previous adjacent original Prefix1/current Step0; currentPrefix0 positive |
| Head initialization | Same default linear head seed42 across all arms |
| Loss | Mean binary BCE; Adam coupled weight decay, no extra penalty |
| Optimizer | Adam lr1e-3, betas0.9/0.999, eps1e-8 |
| Batch | Random positions256, identical seeded epoch orders |
| Budget/selection | Max100epochs, patience10, best trained VAL AUROC then AP |
| Recording | Batch loss every update; post-epoch TRAIN/VAL AUROC/BCE |
| TEST | Forbidden, zero evaluation or selection |
| Compute | One4vCPU32GB CPU5m at0.26USD/hour (low-price GPU unavailable), cap0.28USD/hour, hard1hour and immediate close |

The same pooled feature load is shared across decay arms. Original token shards are retained. Publish code, configuration and numeric curves only, no raw samples, feature banks or trained weights. Missing Math/Multi-hop cells remain empty. Prior LBFGS/PCA and e_t trials have different training/input contracts and are references only.

Status: COMPLETE. Nine independently accepted fits, zero TEST evaluations. [Results](result/RESULTS.md). Instance deletion verified; volume and features retained.

All decay arms use the same CPU FP32 hardware. Source positions and seeded batch order are aligned with the previous e_t trial, but cross-input comparisons are not claimed bitwise identical across CPU/GPU.
