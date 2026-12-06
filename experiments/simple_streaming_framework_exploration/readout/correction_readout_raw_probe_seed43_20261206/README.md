# Raw correction-state readout probes

Test whether correction versus continuation is readable from SAPLMA endpoint or Streaming pooled features, without any centering, scaling or normalization. No original detector retraining. Existing standardized probes are unmatched references only.

| Configuration | Input | Status |
|---|---|---|
| SAPLMA endpoint probe | Current original Step final token | Running; final metrics pending |
| Streaming Step probe | Original raw fixed exponential e_t | Running; final metrics pending |
| Streaming Prefix probe | Original raw fixed exponential c_t | Running; final metrics pending |

| Training parameter | Setting |
|---|---|
| Data | Corrected Qwen, whole-question-family Random43; Logic/Fact/Science |
| Eligibility | Valid original adjacent previous Prefix1, current Step0 |
| Target | Correction Prefix0 positive, continuation Prefix1 negative |
| Candidates | 64 layers per input/domain; 576 independent linear fits |
| Input transform | None; original FP32 values |
| Objective | Mean BCE plus ||w||²/(2N), unpenalized intercept |
| Optimization | Zero initial weights/bias; LBFGS strong_wolfe, max100 iterations |
| Selection | TRAIN fit; VAL AUROC/AP/lower-layer; selected TEST once |
| Reporting | Same VAL-selected head on TRAIN/VAL/TEST; counts, convergence and full saved-prediction acceptance |
| Resources | Four low-price GPUs, total1.00 USD/hour; original one-hour deadline then teardown |

This is a conditional recovery diagnostic, not ordinary Step/Prefix detection. No history-prior matching is claimed. Failure does not prove original hidden states contain no state information. Missing results remain blank.

## Accepted numerical results

# Raw correction versus continuation probes

PARTIAL_INDEPENDENTLY_ACCEPTED. No centering, standardization, L2 feature normalization or new backbone inference. Same raw-feature logistic objective for all three representations.

| Configuration | Raw input |
|---|---|
| SAPLMA endpoint | Current original Step final token |
| Streaming Step | Fixed step exponential pool |
| Streaming Prefix | Fixed full visible Prefix exponential pool |

## TRAIN AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SAPLMA endpoint |  |  | 78.06 |  | 91.53 |
| Streaming Step |  |  | 100.00 |  | 100.00 |
| Streaming Prefix |  |  | 87.52 |  | 99.46 |

## VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SAPLMA endpoint |  |  | 58.02 |  | 61.81 |
| Streaming Step |  |  | 55.26 |  | 66.41 |
| Streaming Prefix |  |  | 59.24 |  | 73.32 |

## TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SAPLMA endpoint |  |  | 52.73 |  | 59.78 |
| Streaming Step |  |  | 54.85 |  | 59.59 |
| Streaming Prefix |  |  | 65.04 |  | 64.09 |

## Selected layers and counts

| Domain | Input | Layer | TRAIN positions | VAL positions | TEST positions | TEST corrections | TEST continuations | Iterations | Max abs gradient |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | last | 1 | 3479 | 1151 | 1285 | 362 | 923 | 97 | 6.734e-05 |
| Logic | e | 51 | 3479 | 1151 | 1285 | 362 | 923 | 100 | 0.00488 |
| Logic | c | 1 | 3479 | 1151 | 1285 | 362 | 923 | 50 | 2.552e-07 |
| Factuality | last | 4 | 5098 | 1672 | 1482 | 151 | 1331 | 100 | 3.49e-05 |
| Factuality | e | 36 | 5098 | 1672 | 1482 | 151 | 1331 | 100 | 0.0008873 |
| Factuality | c | 39 | 5098 | 1672 | 1482 | 151 | 1331 | 100 | 0.003352 |

Eligibility: valid retained label at the immediately previous original Step with Prefix=1, current Step=0. Correction (current Prefix=0) is positive. Labels define eligibility/targets only, not input features. TRAIN-only fitting; VAL AUROC, then AP, then lower layer selects a head independently for each input/domain. Same frozen selected head is reported on all three splits; TEST once.

Objective: mean unweighted BCE + ||w||虏/(2N), unpenalized intercept; weights/bias zero initialized; FP32 LBFGS strong_wolfe, lr1, max100 iterations. Raw5120-dimensional inputs. CPU-completed candidates retained; GPU continuation synthetic logits/objective/gradient checked. Each layer reads causal frozen features once for all three input types; original feature trees retained.

Limits: adjacent correction event diagnosis, not all recovered-state positions; no matching for length, position or error history; fixed solver budget, not proof of convergence or absence of hidden-state information. Previously standardized probes are unmatched references, not this control.
