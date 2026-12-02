> Direct human amendment: fill missing features promptly; verified source-ready training and missing-source completion proceed concurrently. [Authorization](FEATURE_COMPLETION_AUTHORIZATION.json) supersedes the initial handoff restriction on new extraction. The initial manifest remains a historical immutable source freeze.

# Qwen remaining three domains: HaMI Step + previous-state conditioned

Direct human reauthorization supersedes the earlier cancelled single-domain request only through this new run. Run Math, Science and Multi-hop on Cetus, prioritizing completion within one hour of this request. Preserve the cancelled old run and its marker. Existing baseline/HaMI-fixed/previous-state jobs continue. No new RunPod, extra model/seed, new backbone extraction or paid storage is authorized.

## Motivation

Measure transfer of the accepted token-level HaMI Step scorer combined with previous-state-conditioned Prefix to the other three domains. Report domains separately; this extension alone does not establish a mechanism.

| Configuration | Domains | Step | Prefix | Loss | Status |
|---|---|---|---|---|---|
| HaMIStepPreviousState | Math, Science, Multi-hop | Original trainable HaMI token scorer and top-10% probability mean | Fixed exponential .003; g0/g1 mixed by stopgrad(previous own Prefix) | Original CE3 only | Authorized; source and entry audit pending |

## Training parameters and evaluation

| Parameter | Value |
|---|---|
| Model and labels | Same frozen Qwen revision, corrected assets/labels_seed43, whole-question-family Random622 seed43 |
| Layers | 1–64 independently per domain; reuse accepted Logic/Fact without retraining |
| Batch | 256 supervised positions; original full selected token BN membership |
| Optimizer | Adam, lr .001, weight decay .0001 |
| Seed / max epochs / patience | 42 / 100 / 10 |
| Selection | Joint VAL mean Step/Prefix AUROC, mean AP, then lower marginal BCE |
| TEST | One selected frozen evaluation per domain; saved-prediction acceptance; additional independent replay waived by direct human |
| Entry | One continuous PBS entry per domain, measured independent layer concurrency, automatic refill, full-state continuation |
| Time | One-hour target; report measured risk, do not truncate training or change scientific settings |


## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---|---|---|---|---|
| Simple Streaming (HaMI Step + previous-state conditioned) | | | 91.57 | | 89.60 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---|---|---|---|---|
| Simple Streaming (HaMI Step + previous-state conditioned) | | | 85.07 | | 90.08 |

Logic/Factuality are accepted saved-reference results from the parent experiment, not new fits. Full five-domain comparison tables with Streaming/Best baseline/Fixed/S/HaMI-fixed remain maintained in the parent structure record; unfinished cells remain empty. Current status: authorized, not claimed running or completed.

See [HANDOFF.md](HANDOFF.md) for the exact source/gradient, source admission, bounded-I/O, retention and publication contract.
