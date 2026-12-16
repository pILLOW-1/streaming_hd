# Qwen token uncertainty at error transitions

Determine whether uncertainty changes separate correction from persistence and re-entry from continued recovery. Exploratory seed 43 VAL only. No training, TEST, generation or backbone replay. Read only ordered retained_original_step_ids. Generator token context remains original. Labels define event subsets only.

| Configuration | Evidence |
|---|---|
| H | Entropy of full model softmax in nats |
| S | Negative log probability of observed token in nats |

| Training parameter | Value |
|---|---|
| Fits and selection | None |
| Bins | 20 per step, fractional token overlap |
| Windows | Previous and current retained step |
| Contrasts | Current mean, standard deviation, first fifth minus previous last fifth, first minus last fifth |
| Eligibility | Prior positive Prefix, current Step zero, adjacent retained steps with complete predictive rows |
| Uncertainty | Trajectory bootstrap, 95% |
| Controls | Prior run length, step position, current step length |

Status: VAL diagnostics only. Blank cells indicate unavailable or pending measurements. No detector was trained.

The L64 output at token i−1 predicts token i. Missing first-token predictions exclude affected pairs. Each eligible position has equal weight. Events are positive. AUROC (%) uses the raw score without flipping. Prior duration is used only for adjustment. Adjusted differences are OLS event coefficients controlling log prior run length, log retained position and log current token count. Intervals resample trajectories 1,000 times and are pointwise. Logic and Fact have token hashes only. Their entropy uses the pinned output weights without target-ID alignment verification. Fact offsets were checked by reconstruction because the legacy receipt lacks the offset digest.

## Entropy

### Correction vs persistence

| Score | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Mean | 48.33 | 55.36 | 55.51 |  | 51.47 |
| SD | 46.35 | 56.67 | 55.47 |  | 50.74 |
| Boundary change | 47.15 | 50.49 | 51.76 |  | 50.00 |
| Start minus end | 47.69 | 48.92 | 51.25 |  | 47.40 |

### Re-entry vs continued recovery

| Score | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Mean | 55.01 | 56.90 | 45.59 |  | 47.03 |
| SD | 54.35 | 54.35 | 46.34 |  | 47.19 |
| Boundary change | 51.95 | 50.29 | 46.48 |  | 47.89 |
| Start minus end | 51.77 | 49.19 | 47.73 |  | 47.47 |

Event minus control by within-step position, with pointwise 95% intervals.

![Entropy](result/H.png)

## Surprisal

### Correction vs persistence

| Score | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Mean |  |  | 55.38 |  | 50.71 |
| SD |  |  | 55.23 |  | 50.04 |
| Boundary change |  |  | 51.77 |  | 48.58 |
| Start minus end |  |  | 51.27 |  | 47.58 |

### Re-entry vs continued recovery

| Score | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Mean |  |  | 45.83 |  | 46.36 |
| SD |  |  | 46.73 |  | 46.61 |
| Boundary change |  |  | 47.21 |  | 47.73 |
| Start minus end |  |  | 48.14 |  | 46.18 |

Event minus control by within-step position, with pointwise 95% intervals.

![Surprisal](result/S.png)

## Science within-trajectory sensitivity check

Each trajectory with both classes contributes one AUROC. Intervals use 2,000 trajectory resamples. This follow-up was chosen after inspecting pooled VAL results.

| Event | Trajectories | Entropy AUROC (%) | Surprisal AUROC (%) |
|---|---:|---:|---:|
| correction | 110 | 47.96 [43.54, 52.37] | 49.79 [45.10, 54.25] |
| reentry | 79 | 49.70 [45.76, 53.91] | 47.62 [43.93, 51.61] |
