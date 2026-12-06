# Streaming: first-error-inclusive supervision and evaluation

PARTIAL_INDEPENDENTLY_ACCEPTED. Qwen, corrected whole-family Random43. TRAIN/VAL/TEST all retain the first confirmed Step1 and every later valid position. Error-free trajectories are excluded; recovery does not end eligibility. Original causal token history is preserved for pooled features. This is not the previous conditional recovery probe.

AUROC (%) below is measured on this restricted TEST cohort. Unfinished cells are empty.

## Step TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Original Streaming, saved same-cohort evaluation |  |  |  | 80.24 | 85.53 |
| Streaming, first-error-inclusive training |  |  |  | 88.14 | 87.82 |

## Prefix TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Original Streaming, saved same-cohort evaluation |  |  |  | 49.42 | 68.65 |
| Streaming, first-error-inclusive training |  |  |  | 53.91 | 67.93 |

## Selected models and cohort sizes

| Domain | Arm | Layer | Native update/epoch | VAL AUROC (%) | TEST AUROC (%) | TEST AP (%) | TRAIN / VAL / TEST positions |
|---|---|---:|---:|---:|---:|---:|---|
| Logic | step | 51 | 38 | 90.09 | 88.14 | 34.87 | 5717 / 2215 / 2945 |
| Logic | prefix | 35 | 1 | 58.15 | 53.91 | 51.91 | 5717 / 2215 / 2945 |
| Factuality | step | 53 | 23 | 88.69 | 87.82 | 63.44 | 6834 / 2284 / 2185 |
| Factuality | prefix | 51 | 20 | 68.01 | 67.93 | 89.53 | 6834 / 2284 / 2185 |

## Protocol and limits

Original Streaming: independent 64-layer Step/Prefix sweeps, per-position L2 normalization; Step observed LBFGS100 with strong-Wolfe and regularizer1e-4. Prefix uses a frozen selected Step teacher, LBFGS100 initialization and 20 AdamW epochs at lr.001/wd.01, batches of64 trajectories, terminal weight30 and alarm-sync coefficient120. Masked VAL AUROC then AP selects each arm; the original exact-tie guard is retained. Selected TEST runs once per arm/domain. Independent acceptance recomputes selection, metrics, IDs, labels, coverage and hashes from saved predictions without model replay.

Reference rows use only existing original saved predictions with complete current TEST ID/label identity matched before the same mask is applied. Missing source or mismatched identity stays blank; no reference model replay is performed. Original heads were selected on all-position VAL, whereas the masked heads use masked VAL: this is a combined training-and-selection comparison, not an isolated causal training-mask test. Historical TEST has already been inspected. No universal mechanism or statistical-significance claim.

At most four GPUs, approved aggregate<=3.56USD/hour, original one-hour hard cutoff and immediate termination on completion. All original and new reusable pooled features remain on the network volume; no source deletion. Only executable source/configuration and aggregate numerical reports are public.
