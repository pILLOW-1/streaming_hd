# Learnable Step pooling with Adam for correction-state diagnosis

Test whether a supervised content-aware Step readout improves over fixed exponential pooling, separating its effect from changing the optimizer. This is the existing correction-state diagnostic, not a new full Step/Prefix detector or layer search.

| Configuration | Step pooling | Optimizer |
|---|---|---|
| FixedExpAdam | Fixed softmax(3*position) | Adam |
| LearnableExpAdam | softmax(3*position + u.T*h), u zero initialized | Adam |

Fixed Qwen layers: Logic51, Factuality36, Science28. Original frozen5120D token features; no PCA or normalization. Only current-Step tokens enter pooling. Eligible previous adjacent original Prefix1/current Step0; current Prefix0 positive.

| Training parameter | Value |
|---|---|
| Initialization | Simple first linear head default initialization, seed42; query zero |
| Loss | Mean binary BCE; Adam weight_decay1e-4 on all trainable parameters, no extra penalty |
| Optimizer | Simple Adam lr1e-3, betas0.9/0.999, eps1e-8, weight_decay1e-4 |
| Updates | Up to100epochs; patience10; best trained VAL epoch selected |
| Memory | Random positions split256, identical seed42 epoch orders in both arms; oversized token microbatches preserve one256-position update, no history |
| Reporting | TRAIN batch loss every update; full TRAIN/VAL metrics every epoch |
| Selection/evaluation | Fixed layers, final and best VAL descriptive; zero TEST |
| Resources | One cheapest sufficient16GB GPU <=0.28USD/hour, hard1hour, immediate teardown |

Direct human Simple-training instruction supersedes the unexecuted full-batch1000-update proposal. Original Simple training uses100epochs/patience10 and random256-position batches. The task remains binary correction diagnosis, not the full three-state detector. Main controlled contrast is fixed versus learnable pooling under identical Simple Adam settings. Completed original LBFGS e curves are references only. Preserve original shards and volume; never publish samples, packed banks, projection vectors or trained weights.

Status: COMPLETE. All6 fits independently accepted, GPU deleted within17.81minutes. [Results](result/RESULTS.md).
