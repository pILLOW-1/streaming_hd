# Streaming: first-error-inclusive supervision and evaluation

COMPLETE_INDEPENDENTLY_ACCEPTED. Qwen, corrected whole-family Random43. TRAIN/VAL/TEST all retain the first confirmed Step1 and every later valid position. Error-free trajectories are excluded; recovery does not end eligibility. Original causal token history is preserved for pooled features. This is not the previous conditional recovery probe.

New-model AUROC (%) is measured on the first-error-inclusive TEST cohort. The reference row reports the original A_post of the best completed baseline by overall AUROC; no same-cohort-recomputed reference column is displayed. Unfinished cells are empty.

## Step TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Best baseline: original A_post | 78.82 | 85.05 | 90.53 | 84.71 | 85.68 |
| Streaming, first-error-inclusive training |  | 85.43 |  | 88.14 | 87.82 |

## Prefix TEST AUROC

| Configuration | Math | Science | Multi-hop | Logic | Fact |
|---|---:|---:|---:|---:|---:|
| Best baseline: original A_post | 60.91 | 58.95 | 72.64 | 49.37 | 69.92 |
| Streaming, first-error-inclusive training |  | 60.07 |  | 53.91 | 67.93 |

Best-baseline identities (Step / Prefix): Math: Streaming / Streaming; Science: SAPLMA / Global Mean; Multi-hop: Streaming / Streaming; Logic: HaMI / Streaming; Factuality: Streaming / Global Mean. See BEST_BASELINE_REFERENCE.json for the public source and selection values.

## Selected models and cohort sizes

| Domain | Arm | Layer | Native update/epoch | VAL AUROC (%) | TEST AUROC (%) | TEST AP (%) | TRAIN / VAL / TEST positions |
|---|---|---:|---:|---:|---:|---:|---|
| Logic | step | 51 | 38 | 90.09 | 88.14 | 34.87 | 5717 / 2215 / 2945 |
| Logic | prefix | 35 | 1 | 58.15 | 53.91 | 51.91 | 5717 / 2215 / 2945 |
| Factuality | step | 53 | 23 | 88.69 | 87.82 | 63.44 | 6834 / 2284 / 2185 |
| Factuality | prefix | 51 | 20 | 68.01 | 67.93 | 89.53 | 6834 / 2284 / 2185 |
| Science | step | 51 | 24 | 82.83 | 85.43 | 26.97 | 96674 / 32261 / 25032 |
| Science | prefix | 6 | 20 | 65.77 | 60.07 | 68.59 | 96674 / 32261 / 25032 |

## Protocol and limits

Original Streaming: independent 64-layer Step/Prefix sweeps, per-position L2 normalization; Step observed LBFGS100 with strong-Wolfe and regularizer1e-4. Prefix uses a frozen selected Step teacher, LBFGS100 initialization and 20 AdamW epochs at lr.001/wd.01, batches of64 trajectories, terminal weight30 and alarm-sync coefficient120. Masked VAL AUROC then AP selects each arm; the original exact-tie guard is retained. Selected TEST runs once per arm/domain. Independent acceptance recomputes selection, metrics, IDs, labels, coverage and hashes from saved predictions without model replay.

Reference rows report the original A_post from the published baseline decomposition; no reference model replay is performed. Complete current TRAIN/VAL/TEST ID, label and family assignments match the original Logic/Fact runs. Under complete consistent labels, first-error-inclusive AUROC equals A_post. The actual retained-position masks differ slightly because some retained Prefix1 states precede the first retained Step1; the cohort identity record preserves exact counts. Consequently the displayed reference/new differences are descriptive rather than exact same-position effects. Original heads were selected on all-position VAL, whereas masked heads use masked VAL, so training and selection both change. Historical TEST has already been inspected. No universal mechanism or statistical-significance claim.

At most four GPUs, approved aggregate<=3.56USD/hour, original one-hour target, with a direct-human-approved maximum30minute extension after a disk-quota interruption; a subsequent direct-human-approved two-GPU continuation of at most15minutes and0.45USD for unfinished Science Prefix only; immediate termination on completion. All original token banks and all c pools remain. The human explicitly authorized retiring this experiment's completed, strictly VAL-dominated duplicate e caches, retaining every current-best teacher e cache and all models/predictions/results; per-file hashes and domination evidence remain in the private retirement ledger. Only executable source/configuration and aggregate numerical reports are public.
