# Completed Simple Streaming: fixed exponential readouts

Updated labels, question-family random 6:2:2 seed43; training seed42. AUROC (%). Each domain independently searched64 layers using original joint VAL selection, then evaluated its selected frozen model once. Accepted original A2 is reused.

## Step TEST AUROC

| Configuration | Logic | Factuality |
|---|---:|---:|
| A2 external reference, reused | 87.48 | 90.19 |
| Simple Streaming (fixed exponential) | 90.44 | 90.19 |

## Prefix TEST AUROC

| Configuration | Logic | Factuality |
|---|---:|---:|
| A2 external reference, reused | 83.87 | 90.04 |
| Simple Streaming (fixed exponential) | 84.04 | 89.00 |

## Fixed-positive-pool history diagnostics

History means at least one earlier retained Prefix=1, excluding the current position. All positives are retained; only negatives are divided by history.

| Domain | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|
| Logic | 93.34 | 83.94 | 92.88 | 51.62 |
| Factuality | 93.17 | 87.49 | 93.73 | 69.96 |

N/U/R pair AUROCs, mixture weights, denominators and exact identities are in the per-domain JSON records. Both weighted decompositions reconstruct A_post within1e-12.

Validation: all128 candidate checkpoint and saved-VAL hashes, IDs, labels, finite class probabilities, AUROC/AP, global joint selection, VAL thresholds and TEST IDs/labels/coverage/metrics verified from saved arrays by a separate CPU implementation. No additional model inference or TEST replay.

Both paid GPUs stopped after completion; the existing feature volume is retained. A cache-accounting admission stall was corrected without stopping a fit. The retained no-disk loader was bitwise checked against original pooling on six native TRAIN trajectories, including the longest eligible original-TRAIN trajectory per domain; it was installed after the candidate sweep and used for selected TEST input preparation. Detector parameters and source feature values were unchanged.

These are single-seed component-ablation point estimates with independent joint VAL selection. They do not isolate a representation mechanism; the final Step model can change because joint selection changes. No unified motivation document was edited.
