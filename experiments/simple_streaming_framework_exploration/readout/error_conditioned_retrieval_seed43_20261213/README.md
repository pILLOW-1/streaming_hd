# Error-conditioned evidence retrieval
Test whether reading current tokens with unresolved and recovered memories improves post-error discrimination. One independent detector per domain and arm.

| Arm | Read | Write | Contrast |
|---|---|---|---|
| E1 | Fixed pooled | Fixed pooled | No |
| E2 | Memory-query token attention | Fixed pooled | No |
| E3 | Memory-query token attention | Step-guided | No |
| E4 | Memory-query token attention | Step-guided | Matched history |

| Parameter | Value |
|---|---|
| Qwen WD VAL depth | Logic 48, Fact 47, Science 47 |
| Input | Frozen original generation. Ordered retained_original_step_ids only for all detector operations. Labels only as targets and loss masks |
| Split / fit | 43 / 42. Separate from-scratch fits |
| Optimization | Adam 0.001, WD 0.01, complete shuffled trajectories to 256 positions, include remainder |
| Objective | Step + Prefix BCE, detach q in recurrence. E4 adds 0.1 mean correction contrast |
| Memory | Shared 32-D projection per fit. Unit keys. Temperature 0.2, write gain 1. Zero relation weights |
| Selection | Up to 100 epochs, patience 10. Joint VAL mean AUROC, AP, lower BCE |
| Evaluation | Frozen TEST once per arm. Check saved predictions and IDs. Extra replay waived |
| Status | 12/12 verified |

WD is the historical current-step filter at weight decay 0.01. E1¨CE4 use its VAL-selected depth and fit from scratch. Only the event heads read memory. TEST is descriptive across variants.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| E1 | 91.404 | 90.126 | 87.380 |
| E2 | 91.404 | 90.126 | 87.380 |
| E3 | 91.404 | 90.126 | 87.380 |
| E4 | 91.404 | 90.126 | 87.380 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| E1 | 85.981 | 90.589 | 77.653 |
| E2 | 85.973 | 90.585 | 77.647 |
| E3 | 86.003 | 90.586 | 77.600 |
| E4 | 85.991 | 90.601 | 77.436 |
