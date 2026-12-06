# TRAIN-only PCA correction-state probe results

All27 probes independently accepted, GPU deleted within11.51minutes. No TEST. Raw5120 comparator is the previous accepted max1000 fixed-layer run, not a new raw fit.

## Final VAL AUROC (%)

| Domain | Representation | Fixed layer | Raw5120 | PCA32 | PCA128 | PCA512 |
|---|---|---:|---:|---:|---:|---:|
| Logic | SAPLMA endpoint | 1 | 58.05 | 55.81 | 55.11 | 58.58 |
| Logic | Streaming e | 51 | 55.59 | 57.11 | 55.24 | 53.60 |
| Logic | Streaming c | 1 | 59.25 | 61.45 | 58.94 | 59.22 |
| Factuality | SAPLMA endpoint | 4 | 61.80 | 57.03 | 62.34 | 62.65 |
| Factuality | Streaming e | 36 | 66.53 | 62.31 | 64.60 | 65.24 |
| Factuality | Streaming c | 39 | 73.44 | 65.25 | 66.29 | 71.32 |
| Science | SAPLMA endpoint | 8 | 57.50 | 54.94 | 56.41 | 57.24 |
| Science | Streaming e | 28 | 56.36 | 56.55 | 61.17 | 57.86 |
| Science | Streaming c | 29 | 55.81 | 65.13 | 55.54 | 58.18 |

No additional layer search. All configurations use the same target and positions, fresh zero initialization, identical L2 coefficient and native convergence rules. Final comparisons do not mix final and peak VAL. The summary separately records peak VAL and its update. Choosing the best PCA dimension using VAL is exploratory; no held-out TEST claim is made.

## Curves

![VAL AUROC](figures/val_auroc.png)

![TRAIN BCE](figures/train_bce.png)

## Training and provenance

PCA is unsupervised and fitted on eligible TRAIN positions only. Subtract TRAIN mean, no scaling or whitening. A seed42 randomized basis with q544/4power iterations supplies nested32/128/512 projections. Basis orthogonality, mean/basis SHA and private saved projection identity verified. VAL perturbation leaves TRAIN projection unchanged in the numerical gate. Original raw comparator is uncentered; an unpenalized intercept makes a fixed mean shift absorbable, although finite numerical stopping can differ.

LBFGS max1000/max_eval1250, mean BCE+weight squared/(2N), bias unpenalized, lr1/history100/strong_wolfe, grad1e-7/change1e-9. Actual accepted-update trajectories and native stop reasons are retained. Early change stopping does not prove the gradient threshold was met.

Independent acceptance uses saved TRAIN/VAL IDs, labels, logits, scores and final weights only. No additional inference or current TEST rows. Original shards and existing volume retained. No claim that PCA proves state information absent or establishes a baseline failure mechanism.


Numerical recovery: Science endpoint PCA initially failed the strict orthogonality gate before any probe fit. Its basis was reorthogonalized using FP64 QR, preserving each nested column span, and the original2e-4 gate was retained. A synthetic perturbed-basis branch test passed; all other accepted fits were preserved. Initial pca_r1.py and repaired pca.py are versioned. The actual before/after errors are 0.0002308487892150879 / 2.384185791015625e-07.
