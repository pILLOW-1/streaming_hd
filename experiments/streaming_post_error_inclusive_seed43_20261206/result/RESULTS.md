# Streaming: first-error-inclusive supervision and evaluation

PARTIAL_INDEPENDENTLY_ACCEPTED. Qwen, corrected whole-family Random43. TRAIN/VAL/TEST all retain the first confirmed Step1 and every later valid position. Error-free trajectories are excluded; recovery does not end eligibility. Original causal token history is preserved for pooled features. This is not the previous conditional recovery probe.

New-model AUROC (%) is measured on the first-error-inclusive TEST cohort. The original row reports the existing A_post as requested; no same-cohort-recomputed reference column is displayed. Unfinished cells are empty.

## Step TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Original Streaming A_post |  |  |  | 80.55 | 85.68 |
| Streaming, first-error-inclusive training |  |  |  | 88.14 | 87.82 |

## Prefix TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Original Streaming A_post |  |  |  | 49.37 | 69.51 |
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

Reference rows report the original A_post using saved predictions; no reference model replay is performed. Complete current TRAIN/VAL/TEST ID, label and family assignments match the original Logic/Fact runs. Under complete consistent labels, first-error-inclusive AUROC equals A_post. The actual retained-position masks differ slightly because some retained Prefix1 states precede the first retained Step1; the cohort identity record preserves exact counts. Consequently the displayed reference/new differences are descriptive rather than exact same-position effects. Original heads were selected on all-position VAL, whereas masked heads use masked VAL, so training and selection both change. Historical TEST has already been inspected. No universal mechanism or statistical-significance claim.

At most four GPUs, approved aggregate<=3.56USD/hour, original one-hour target, with a direct-human-approved maximum30minute extension after a disk-quota interruption; immediate termination on completion. All original token banks and all c pools remain. The human explicitly authorized retiring this experiment's completed, strictly VAL-dominated duplicate e caches, retaining every current-best teacher e cache and all models/predictions/results; per-file hashes and domination evidence remain in the private retirement ledger. Only executable source/configuration and aggregate numerical reports are public.
