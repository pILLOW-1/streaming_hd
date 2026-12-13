# Event-specific contextual pooling
Test whether historical context and separate token pools help recovery without changing Step predictions.

| Arm | Event pools | History readout |
|---|---|---|
| E0 | Fixed exponential | None |
| E1 | Two learned distributions | None |
| E2 | Fixed exponential | Prior mean |
| E3 | Two learned distributions | Prior mean |
| E4 | Two history-conditioned distributions | Prior mean |

| Parameter | Value |
|---|---|
| Model | Frozen Qwen3.8-27B. Split 43, fit seed 42 |
| Step | Frozen WD checkpoint at Logic 48, Fact 47, Science 47. Saved VAL and TEST Step probabilities |
| Event layer shortlist | Logic 48/47, Fact 47/50, Science 47/34. Exploratory, informed by earlier experiments |
| History | Ordered retained_original_step_ids only across all splits. Original frozen token text. No label inputs |
| Training | Adam 0.001, WD 0.01. Complete shuffled trajectories to 256 positions with overflow |
| Objective | Step and Prefix BCE with fixed Step, two recurrent event heads. No joint training across arms or domains |
| Selection | Joint VAL mean AUROC, mean AP, lower BCE. Patience 10, max 100. Frozen TEST once per selected arm |
| Verification | Saved ID, label, coverage and metric checks. Additional inference waived by user |
| Status | 15/15 verified |

WD is the historical current-step filter at weight decay 0.01. E0-E4 freeze WD Step and select event depth independently by VAL. TEST is descriptive across variants.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| E0 | 91.404 | 90.126 | 87.380 |
| E1 | 91.404 | 90.126 | 87.380 |
| E2 | 91.404 | 90.126 | 87.380 |
| E3 | 91.404 | 90.126 | 87.380 |
| E4 | 91.404 | 90.126 | 87.380 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| E0 | 85.877 | 90.125 | 78.223 |
| E1 | 85.847 | 90.482 | 78.219 |
| E2 | 86.227 | 90.673 | 78.737 |
| E3 | 86.225 | 90.160 | 78.742 |
| E4 | 86.517 | 90.004 | 78.742 |
