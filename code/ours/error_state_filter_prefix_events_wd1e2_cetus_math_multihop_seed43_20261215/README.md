# Cetus E1 scientific modules

Exact AST-equivalent model, retained trajectory recurrence, pooling and regression checks from immutable reference `981e254d2d1d65bf469e5ef7487909791e060163`. The complete frozen training/selection/once-TEST implementation is `code/ours/error_state_filter_prefix_events_wd1e2_seed43_20261215/worker.py`. The private Cetus adapter only binds accepted native token sources and deployment paths. Raw features, labels, predictions and weights are retained privately.

`pooling_e1.py` excludes all non-retained token intervals and uses the frozen double-precision prefix accumulator with FP32 outputs. It must not be replaced with an all-original-prefix cache.
