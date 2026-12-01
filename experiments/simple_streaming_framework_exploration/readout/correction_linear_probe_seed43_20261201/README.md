# Correction versus continuation linear probes

Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED.

## Motivation

Check whether original current-step pooled e or Prefix-pooled c linearly separates correction from continuation before changing the streaming detector. Diagnostic probes only; frozen backbone/features.

| Configuration | Input | Eligibility | Target |
|---|---|---|---|
| e probe | Original fixed exponential e_t | Valid previous original Prefix1/currentStep0 | Current Prefix0 correction |
| c probe | Original fixed exponential c_t | Same | Same |

## Training parameters

| Parameter | Setting |
|---|---|
| Domains / labels | Qwen Logic/Fact corrected whole-family Random43 |
| Layers |64 independent probes/input/domain;256 fits |
| Scaling | Mean/std fitted on eligible TRAIN only; same for VAL/TEST |
| Logistic regression | Unweighted BCE;L2 C1, unpenalized intercept |
| Solver | LBFGS strong_wolfe,100iterations,seed42 |
| Selection | VAL AUROC then AP then lower layer |
| TEST | Selected head once per domain/input;4calls |

## VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e probe | | | | | |
| c probe | | | | | |

TRAIN/VAL/TEST will be reported for the same VAL-selected head. No mechanism conclusion or motivation adoption.


# Correction/continuation linear probes

TRAIN-fitted feature scaling and L2 C1 logistic regression;100 LBFGS iterations. All64 layers/input/domain audited; four VAL-selected frozen heads each evaluated on TEST once. No original detector retraining or TEST-based selection.

## TRAIN AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 100.00 | | 100.00 |
| c_t linear probe | | | 99.68 | | 99.99 |

## VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 56.31 | | 64.29 |
| c_t linear probe | | | 58.91 | | 69.80 |

## TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 50.78 | | 58.87 |
| c_t linear probe | | | 57.87 | | 56.27 |

Selected layers: {"Logic": {"e": 2, "c": 1}, "Factuality": {"e": 36, "c": 39}}.

Fits reaching the iteration cap: 256/256; results describe this fixed solver budget, not a proof of intrinsic linear inseparability or a mechanism conclusion.
