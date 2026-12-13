# Forecast the unresolved state at several horizons

A strong Step readout can still fail to recognize old errors. Learn a causal forecast of the error at a later position from the hidden state at an earlier one, then read the forecast when it comes due. Predictions at t use observations through t only.

| Configuration | Target and readout |
|---|---|
| WD | Frozen current-step filter, weight decay 0.01 |
| H1 | Predict Step and existing-error state at the next retained step |
| H2 | Average forecasts due now from lags 1, 2, 4, 8 and 16 |
| H3 | Combine H2 and the current-step forecast with equal weight |
| S | Science only, diagnostic composition of archived temporal T2 and ridge Step. No refit. |

| Parameter | Value |
|---|---|
| Inputs | Frozen original token text. Retained steps only in chronological order, trajectory reset. No future or label input. |
| Training | Separate detectors for Qwen Logic, Fact and Science. Seed 43 fixed layers. Ridge coefficients from TRAIN, extrapolation masked at trajectory boundaries. |
| Target | Step and Prefix-positive-without-new-error. Future labels are TRAIN targets only. |
| Selection | TRAIN family splits 4317 to 4319. Select Step and conditional persistence residuals separately with a variability penalty. Compare joint and events-only output on VAL. |
| Stop | No TEST unless VAL gains reach Step +1 pp, Prefix +2 pp and both post-error gains are positive. |

Status: development screening complete. No frozen TEST result. [Development results](result/RESULTS.md)

## Reproduction note

The original worker (3c400d0fc89e9c6a30f444e268dd35ced9c33a956f858e020bff1bae0064623e) recorded the launcher digest. The collected receipt preserves that digest separately and identifies the executed worker. This copy hashes its own source directly. The change affects provenance only. No prediction was rerun.
