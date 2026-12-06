# Streaming trained on first error and subsequent positions

Test the original Streaming detector under supervision restricted to the first confirmed Step error and all subsequent valid positions. Use the identical cohort rule in TRAIN, VAL and TEST. Recovery does not end eligibility; later clean steps and renewed errors remain. Error-free trajectories are excluded. Preserve the full causal hidden-state history when constructing e_t/c_t; do not restart the Prefix pool at the first error.

| Configuration | Training positions | VAL/TEST positions | Status |
|---|---|---|---|
| Best baseline reference | Historical accepted fits, highest overall AUROC per domain/arm | Original A_post from published decomposition | Verified public source |
| Streaming post-error inclusive | First Step1 inclusive and later valid positions | Identical first-error-inclusive mask | COMPLETE_INDEPENDENTLY_ACCEPTED |

| Training parameter | Value |
|---|---|
| Data | Corrected Qwen whole-family Random43; Logic, Fact, Science |
| Layers | Each Step/Prefix64 layers, independent parameters and selection |
| Readouts | Native Step exponential and full causal Prefix exponential |
| Transform | Original per-position L2 normalization, no dataset-statistics scaling |
| Step | Original observed LBFGS100, strong_wolfe, seed42, regularizer1e-4 |
| Prefix | Original LBFGS100 init; AdamW lr.001/wd.01,20epochs,64 trajectories |
| Prefix objective | Weighted BCE, final30, frozen selected Step teacher synchronization120 |
| Selection | Masked VAL AUROC then AP, native exact-tie guard |
| TEST | Frozen selected model once per arm/domain, saved-only metric/coverage checks |
| Resources | Initial at most4 GPUs <=3.56USD/hour; human-approved30min extension, then max2GPU/15min/0.45USD unfinished Science Prefix continuation; immediate teardown |

Original token banks and all c pools remain. The human explicitly authorized retiring own completed strictly VAL-dominated e caches while preserving all current-best teacher e banks and model/prediction/result records. No backbone extraction or new private data recipient. Candidate/accepted status is distinct; unfinished cells are empty. Only source/configuration and numeric reports are published.

## Accepted results

[Results and original A_post reference](result/RESULTS.md). Status: COMPLETE_INDEPENDENTLY_ACCEPTED.
