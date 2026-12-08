# Cetus Math and Multi-hop extension

Evaluate the frozen selective stop-gradient error-state filter on the two remaining Qwen domains. This extension is separate from the original baseline135 and HaMI Prefix15, and preserves the previously accepted Logic, Factuality and Science results.

| Configuration | Input | State and gradient contract |
|---|---|---|
| Error-state filter (stop-gradient; trajectory batch) | Accepted unnormalized FP32 exponential Step pools, every original intermediate step | Stop previous Prefix and history match in Step logit; stop past Step weights in matching; stop current Step in both transitions; preserve transition-state BPTT and transition temperature gradients |

| Training parameter | Setting |
|---|---|
| Candidates | 64 independently initialized layers per domain |
| Initialization | Frozen state model, seed42, zero history coefficients, initial temperature1 |
| Batches | NumPy default_rng42 trajectory shuffle each epoch; accumulate complete trajectories to at least256 retained positions; retain overflow and tail |
| Loss | Step BCE plus Prefix BCE, divided by actual supervised position count |
| Optimizer | FP32 Adam, learning rate0.001, weight decay0.0001 |
| Budget | At most100epochs, patience10 |
| Selection | Joint VAL mean AUROC, mean AP, then lower marginal BCE |
| TEST | Selected frozen checkpoint once per domain; independent saved-prediction metrics/ID/label/coverage/hash checks |
| Execution | One continuous multi-layer PBS owner per domain; independent state and measured safe refill; complete checkpoint continuation |
| Data | Reuse exact accepted full-step pools; only COPY between allocated nodes; original feature banks retained |

**Status:** COMPLETE_INDEPENDENTLY_ACCEPTED. Each completed domain is independently checked from saved predictions.

No RunPod instance, new backbone forward, new feature extraction, accepted result replay, or extra VAL/TEST evaluation is authorized by this extension. Existing healthy baseline jobs remain intact.
