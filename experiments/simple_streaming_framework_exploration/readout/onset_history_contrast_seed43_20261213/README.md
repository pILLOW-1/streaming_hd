# Qwen onset history contrasts

Does the change since a suspected error distinguish persistence from recovery better than the trajectory mean? Each event head adds a zero-initialized linear readout. At each earlier step j after the first, compare the mean before j with an EMA starting at j (update rate 0.25). Average contrasts over possible last onsets with weight q[j] times the product of subsequent no-error scores through t-1. Missing mass contributes zero. H1 replaces the EMA with the current representation. H4 replaces past q with 0.1.

| Arm | Extra event inputs |
|---|---|
| H1 | Current minus pre-onset mean |
| H2 | Post-onset EMA minus pre-onset mean |
| H3 | Previous mean and H2 |
| H4 | Previous mean and constant-hazard H2 |

| Parameter | Value |
|---|---|
| Domains | Separate Logic, Fact, Science detectors |
| Step | Frozen WD 0.01 scores, layers 48 / 47 / 47 |
| Event layer | Previous E2 VAL selection, 47 / 47 / 34 |
| History | Ordered retained original IDs only, all splits. Frozen original text features. Labels only as targets. |
| Arithmetic | FP32 pooling and memory, FP16 cached contrasts, FP32 linear heads |
| Training | Split 43, seed 42, full trajectories to 256 positions, Adam 0.001, WD 0.01 |
| Selection | Joint VAL AUROC, AP, then lower BCE. Up to 100 epochs, patience 10 |
| Evaluation | One frozen TEST per arm. ID, label, coverage and pair checks. Independent replay waived by user. |
| Status | 12/12 verified |

WD is the historical current-step filter at weight decay 0.01. H1-H4 reuse the Step predictions and the prior E2 VAL event depth. TEST is descriptive across variants.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| H1 | 91.404 | 90.126 | 87.380 |
| H2 | 91.404 | 90.126 | 87.380 |
| H3 | 91.404 | 90.126 | 87.380 |
| H4 | 91.404 | 90.126 | 87.380 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| H1 | 86.315 | 90.403 | 78.195 |
| H2 | 86.129 | 90.682 | 78.092 |
| H3 | 85.880 | 90.365 | 79.587 |
| H4 | 86.032 | 90.478 | 78.300 |
