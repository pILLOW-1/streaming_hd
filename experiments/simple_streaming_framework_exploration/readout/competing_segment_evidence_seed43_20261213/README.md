# Competing segment evidence
Estimate persistence, release and re-entry under three switching rates. Test whether state-dependent evidence transfers to held-out questions.

| Configuration | Adjustment |
|---|---|
| Step01 | New error only |
| Prefix01 | Unresolved only |
| Both01 | Both |
| Step10 | New error only, stronger penalty |
| Prefix10 | Unresolved only, stronger penalty |
| Both10 | Both, stronger penalty |

| Parameter | Value |
|---|---|
| Source | Independent WD 0.01 Qwen TRAIN out-of-fold predictions, existing selected depth per domain |
| History | Ordered retained_original_step_ids verified. Original position IDs. Labels only for loss and metrics |
| Filter | Switch priors 0.015, 0.12, 0.45. Correction logit innovation modulates exit. New errors reset to unresolved |
| Fit | Offset logistic regression, L2 0.01 or 0.1. Six Newton steps. Clip adjustment at 1.5 |
| Split | Swap disjoint question halves inside each of five folds, seed 723 + fold |
| Advance | Positive Step and Prefix, Prefix post at least +1 pp and pre at least -0.5 pp in each domain. No further evaluation if rejected |
| Status | TRAIN screen only. No VAL or TEST inference |

## Step TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Step01 | | | | | |
| Prefix01 | | | | | |
| Both01 | | | | | |
| Step10 | | | | | |
| Prefix10 | | | | | |
| Both10 | | | | | |

## Prefix TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Step01 | | | | | |
| Prefix01 | | | | | |
| Both01 | | | | | |
| Step10 | | | | | |
| Prefix10 | | | | | |
| Both10 | | | | | |
