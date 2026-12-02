# Previous-state-conditioned Simple Streaming: accepted results

Updated labels, question-family random6:2:2 seed43; training seed42;64 independent layers per domain; joint VAL selection; one frozen TEST per domain. AUROC (%).

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 | 85.35 | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) | **79.85** | 85.35 | **91.19** | **93.52** | **90.36** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | 73.98 | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 | **76.35** | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) | 61.61 | 75.82 | **84.88** | 90.49 | **89.77** |


## Selection and exact metrics

| Domain | Layer | Epoch | Step AP | Prefix AP | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | 47 | 3 | 19.83 | 46.42 | 93.62 | 85.74 | 92.76 | 56.00 |
| Factuality | 47 | 4 | 52.02 | 84.17 | 93.35 | 87.65 | 94.60 | 70.33 |

History diagnostics use the established fixed complete positive pool and earlier retained Prefix=1 negative-history rule. Decompositions, counts, exact values and source/checkpoint/prediction hashes are retained in domain JSON. Results are descriptive single-seed estimates; no mechanism claim or new motivation finding is adopted. No additional model replay.

Multi-hop: layer47, epoch2; Step AP64.39604385995592%, Prefix AP91.50785381420953%; exact seven metrics and provenance are in[Multi-hop.json](Multi-hop.json). Science is independently accepted. Original Logic/Factuality history diagnostics remain immutable; no new history-diagnostic model inference was performed.

## Math completion

All64 independent candidates and the single frozen TEST are independently CPU accepted. Own joint VAL selected layer33 epoch2. Step/Prefix TEST AUROC are79.85430098538792%/61.61288153963295%. The54 previously completed candidates were retained; only10 missing-layer inputs were recovered with exact native controls. Selected TEST used verified source copies. Full metrics, thresholds, checkpoint/prediction hashes and actual source identities are in[Math.json](Math.json). No additional VAL/TEST inference or original A2 run was performed.

## Science completion and source-control limit

All64 candidates and one frozen selected TEST passed independent saved-prediction CPU acceptance. Joint VAL selected layer34 epoch2; TEST Step/Prefix AUROC are85.35473354345989%/75.81587605432596%. Full metrics, frozen VAL thresholds and checkpoint/prediction/source hashes are in [Science.json](Science.json). The directly approved substitute-control procedure verifies the same frozen generator against the original Math full-input64-layer BF16 reference plus Science own hidden-state/API and causal checks; fullScience bytes/shapes/current43 identity and coverage passed independent CPU verification. Historical Science BF16 bitwise equality is not established. No additional VAL or TEST inference, accepted-candidate retraining or original A2 execution was performed.
