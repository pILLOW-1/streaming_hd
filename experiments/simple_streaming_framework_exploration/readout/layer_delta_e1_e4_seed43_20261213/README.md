# Layer differences in the error-state filter

Can layer updates distinguish persistence from correction? One Qwen detector per domain and arm. Compare to the archived current-step WD 0.01 filter.

| Arm | Step | Correction and re-entry |
|---|---|---|
| E1 | Current minus earlier layer | Same difference |
| E2 | Current layer | Current minus earlier layer |
| E3 | Current and earlier layers | Same concatenation |
| E4 | Current layer and difference | Same concatenation |

| Parameter | Setting |
|---|---|
| Features | Fixed within-step exponential, ordered retained original IDs only. Labels only as targets |
| Search | Layers 1–64, gaps 1, 4, 8, 16 with both layers present. 227 pairs per arm |
| Training | Adam 0.001, WD 0.01, seed 42, whole trajectories until 256 positions, stop-gradient Step in filter, marginal BCE |
| Selection | Split 43, 100 epochs, patience 10. Joint VAL AUROC then AP then lower BCE |
| Evaluation | One frozen TEST per arm and domain. Verify from saved predictions only |

## Status

12/12 independently verified. [Results](result/RESULTS.md)
