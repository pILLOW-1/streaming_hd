# Accepted-iteration curves for nine fixed correction probes

Determine whether TRAIN loss and VAL AUROC are still improving near the prior100-iteration budget. This is a fresh optimization-trajectory diagnostic of nine already selected layers, not another layer search.

| Domain | Input | Fixed layer |
|---|---|---:|
| Logic | SAPLMA endpoint |1|
| Logic | Streaming Step e |51|
| Logic | Streaming Prefix c |1|
| Fact | SAPLMA endpoint |4|
| Fact | Streaming Step e |36|
| Fact | Streaming Prefix c |39|
| Science | SAPLMA endpoint |8|
| Science | Streaming Step e |28|
| Science | Streaming Prefix c |29|

| Parameter | Setting |
|---|---|
| Eligibility | Valid adjacent previous original Prefix1, current Step0 |
| Positive | Current Prefix0, correction |
| Features | Original frozen raw5120D, no centering/scaling/normalization |
| Initialization | Fresh zero weights and bias |
| Objective | Mean unweighted BCE + ||w||²/(2N), bias unpenalized |
| Optimizer | FP32 LBFGS lr1, strong_wolfe, history100, max1000 iterations/max1250 closure evaluations |
| Tolerances | grad1e-7, change1e-9; preserve early convergence |
| Curves | Initial plus every accepted update: TRAIN BCE/objective, VAL AUROC, gradient, function evaluations |
| Numerical gate | Instrumented vs unmodified pinned native LBFGS; same model/optimizer trajectory |
| Data | TRAIN/VAL only; current TEST rows removed before loading |
| TEST | Forbidden; no TEST metrics, model replay or selection |
| Execution | Cheapest sufficient GPU; one-hour hard cap; checkpoints and immediate teardown |

Convergence and VAL ranking are distinct. Historical100-iteration points are references, not claimed bitwise reruns across devices. Increasing the native max_iter also raises default max_eval from125 to1250. Curves are descriptive; no TEST or final detector claim is produced.

## Completion

All nine TRAIN/VAL probes independently accepted. GPU deleted within 14.40 minutes. TEST evaluations:0. [Curves and summary](result/RESULTS.md).
