# Error-state filter with supervised correction and re-entry

The filter estimates whether a previous error has been corrected or has reappeared. Direct labels for each transition provide a training signal on the steps where that event is possible.

| Configuration | Detector | Training objective |
|---|---|---|
| Error-state filter with event supervision | Three linear event heads with the stop-gradient error-state recurrence | Step BCE + Prefix BCE + correction BCE + re-entry BCE |

| Training parameter | Setting |
|---|---|
| Backbone and domains | Frozen Qwen3.8-27B. RunPod covers Logic, Factuality and Science. Cetus covers Math and Multi-hop. |
| Split and initialization seeds | 43 and 42 |
| Candidate layers | 1–64, trained independently in each domain |
| Batch | Complete shuffled trajectories, accumulated to at least 256 retained positions except the last batch |
| Optimization | Adam, learning rate 0.001, weight decay 0.0001 |
| Epoch limit and patience | 100 and 10 |
| Selection | Mean VAL Step and Prefix AUROC, then mean AP, then lower mean marginal BCE |
| Evaluation | One frozen TEST evaluation per domain, with independent checks on saved predictions |

Across all splits, the detector first selects the ordered retained original step IDs. Frozen generator features come from the original text. Predictions keep the original IDs. Training labels define loss targets and eligibility.

On steps with current Step label zero, supervise correction when the previous retained Prefix is one, targeting one minus the current Prefix. Supervise re-entry when the previous retained Prefix is zero and a still earlier retained Prefix was one, targeting the current Prefix. Each auxiliary BCE averages over its own batch risk set, with unit weight and zero contribution for an empty set. The predicted state drives the forward recurrence. The two supervision terms reuse its event probabilities.

**Status** 5 of 5 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **80.51** | **87.16** | 90.81 | **93.80** | **90.11** |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | **80.51** | 86.01 | **91.23** | 93.64 | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **67.05** | **77.61** | **86.08** | 91.88 | **90.61** |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | 66.44 | 75.79 | 85.54 | **92.72** | 90.58 |

## Cetus Math and Multi-hop extension

[Protocol and domain status](extensions/cetus_math_multihop_20261208/README.md). The two additional domains retain the frozen model, stop-gradient and selection definitions; unfinished cells remain blank.
