# Verified Simple Streaming: fixed exponential readouts (partial five-domain scope)

Updated labels, question-family random 6:2:2 seed43; training seed42. AUROC (%). Each domain independently searched64 layers using original joint VAL selection, then evaluated its selected frozen model once. External baseline results are reused without refitting.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 | 85.35 | **90.44** | **93.52** | **90.19** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | 73.98 | 83.96 | **91.64** | **89.05** |
| Simple Streaming (fixed exponential) | 61.34 | **76.35** | **84.04** | 90.78 | 89.00 |

Best baseline is the per-column maximum over independently accepted baseline TEST results, including Streaming. It is a descriptive comparison row, not one trained model. Missing cells remain blank; verified fixed-exponential results cover all five domains. Bold uses exact values before rounding.

| Best baseline method | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Step | Streaming | SAPLMA | HaMI | Streaming | Streaming |
| Prefix | Streaming | Global Mean | Streaming | Streaming | Global Mean |

[Baseline reference snapshot](../../references/baselines_seed43.json).

## Fixed-positive-pool history diagnostics

History means at least one earlier retained Prefix=1, excluding the current position. All positives are retained; only negatives are divided by history.

Exact five-domain-keyed history diagnostics are stored in [history_diagnostics.json](history_diagnostics.json); unfinished domains are null. Per-domain records retain all available N/U/R counts and decompositions.

N/U/R pair AUROCs, mixture weights, denominators and exact identities are in the per-domain JSON records. Both weighted decompositions reconstruct A_post within1e-12.

Validation: all128 candidate checkpoint and saved-VAL hashes, IDs, labels, finite class probabilities, AUROC/AP, global joint selection, VAL thresholds and TEST IDs/labels/coverage/metrics verified from saved arrays by a separate CPU implementation. No additional model inference or TEST replay.

Both paid GPUs stopped after completion; the existing feature volume is retained. A cache-accounting admission stall was corrected without stopping a fit. The retained no-disk loader was bitwise checked against original pooling on six native TRAIN trajectories, including the longest eligible original-TRAIN trajectory per domain; it was installed after the candidate sweep and used for selected TEST input preparation. Detector parameters and source feature values were unchanged.

These are single-seed configuration point estimates with independent joint VAL selection. They do not isolate a representation mechanism; the final Step model can change because joint selection changes. No unified motivation document was edited.

## Science completion and validation limit

All64 candidates and one frozen TEST are independently CPU accepted; joint VAL selected layer34 epoch2. Step/Prefix TEST AUROC are85.35473354345989%/76.35279540568594%. Missing inputs were recovered under the directly approved substitute-control procedure: the same frozen generator passes the original Math full-input64-layer BF16 control plus Science hidden-state/API and causal checks. Complete Science bytes, shapes, current seed43 identities and coverage passed an independent CPU gate. Historical Science BF16 bitwise equality is not established. Actual source index/plan/control-amendment and acceptance hashes are recorded in[Science.json](Science.json); no additional detector inference was used for acceptance.
