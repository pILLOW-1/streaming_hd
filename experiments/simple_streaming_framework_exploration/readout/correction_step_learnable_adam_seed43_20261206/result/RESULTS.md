# Simple-style Adam: fixed and learnable Step pooling correction probes

All6 fits independently accepted. GPU deleted within17.81minutes of the original budget start (including an unsuccessful inventory request). No TEST.

The target is correction versus continuation at previous adjacent original Prefix1/current Step0, using the same fixed e layers: Logic51, Fact36, Science28. This is a binary diagnostic; Simple supplies the position-batch/optimizer/initialization/early-selection regime, not the full three-state task.

## TRAIN AUROC at VAL-selected checkpoint (%)

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| FixedExpAdam |  | 75.19 |  | 84.20 | 99.93 |
| LearnableExpAdam |  | 79.39 |  | 61.54 | 91.98 |

## VAL AUROC at selected checkpoint (%)

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| FixedExpAdam |  | 59.24 |  | 56.98 | 65.06 |
| LearnableExpAdam |  | 57.42 |  | 54.92 | 60.93 |

## Training and selected epochs

| Domain | Configuration | Selected epoch | Trained epochs | Adam updates | Final TRAIN AUROC (%) | Final VAL AUROC (%) |
|---|---|---:|---:|---:|---:|---:|
| Logic | FixedExpAdam | 4 | 14 | 196 | 94.76 | 55.88 |
| Logic | LearnableExpAdam | 1 | 11 | 154 | 98.25 | 51.04 |
| Factuality | FixedExpAdam | 53 | 63 | 1260 | 99.98 | 64.98 |
| Factuality | LearnableExpAdam | 3 | 13 | 260 | 99.89 | 57.22 |
| Science | FixedExpAdam | 1 | 11 | 2695 | 85.07 | 57.99 |
| Science | LearnableExpAdam | 1 | 11 | 2695 | 91.27 | 53.41 |

Same seed42 Simple linear Step-head initialization (exact parameter equality checked), same shuffled position order per epoch, batch256, Adam lr1e-3/betas0.9/0.999/eps1e-8/weight_decay1e-4. Unweighted binary BCE, no extra N-dependent L2. Max100epochs and patience10 on VAL AUROC, then AP tie-break; only trained epochs are selectable. The earlier unexecuted full-batch1000-update proposal was superseded by the direct human Simple-training instruction.

Learnable pooling uses softmax(3position+u.T*h) with u=0 initially. Fixed arm freezes u=0. No PCA, centering or scaling; frozen BF16 tokens are evaluated in FP32. Scalar factorization exactly matches vector pooling and all parameter gradients in the numerical gate. Oversized token microbatches preserve a single256-position update. Only current-Step tokens are packed; no repeated Prefix/history computation. TRAIN batch loss is recorded at every update; full TRAIN/VAL metrics at each epoch.

Source signatures/byte counts/native identities and packed bytes/SHA/complete position coverage checked. New packed banks and private weights remain on the existing network volume; original feature shards retained. Independent acceptance checks saved final and selected TRAIN/VAL IDs/labels/logits/AUROC/BCE, Adam state and update counts without constructing a model or replaying inference. No current TEST rows admitted.

Previous LBFGS and PCA probes differ in initialization, batching and regularization, and are not optimizer-only causal controls. FixedExpAdam versus LearnableExpAdam is the controlled contrast here. One seed/three domains; no mechanism, significance or held-out TEST gain claim.

![TRAIN and VAL](figures/train_val_auroc.png)

![VAL comparison](figures/val_auroc.png)

![TRAIN loss](figures/train_bce.png)
