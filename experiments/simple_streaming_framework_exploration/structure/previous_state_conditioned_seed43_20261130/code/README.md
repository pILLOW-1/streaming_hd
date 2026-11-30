# Previous-state-conditioned Simple Streaming executable source

`worker.py` implements the three independent linear heads, detached own-prediction causal state, original position batches and full-state training continuation. Each mini-batch recomputes causal gates using its current parameter snapshot. The sequential GPU kernel disables fused floating-point operations and is checked bitwise against an independently expressed step-by-step recurrence.

`controller.py` uses one shared atomic layer queue across two pods, disjoint claims, measured memory peaks and automatic refill. Candidate state and selection are independent. `accept_saved.py` independently verifies saved predictions and candidate selection without model inference; `diagnose_saved.py` computes the existing history/state statistics from the same saved TEST file.

The runtime uses Python3, PyTorch2.8.0+cu128, Triton and scikit-learn1.7.2. Both GPUs are RTX4090. `runpod_control.py`, `operate.py` and `status.py` are task-scoped local transport/control helpers; they reference the existing local credential wrapper without containing credentials.

The native dataset, pooling, selection and metric primitives are imported from the retained RunPod source path `/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code`. Exact source hashes are preserved in the result provenance. This is a frozen dependency and execution binding, not the name of this independent framework. The feature volume remains `/workspace/qwen_relation`; no backbone is loaded or forwarded.

The private immutable `SPLIT.json` is staged at runtime next to the worker. Its SHA256 is61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac, an independently checked Logic/Factuality view of full corrected family seed43 eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2. It is excluded from Git together with raw data, features, predictions and weights. Obtain the authorized canonical labels separately.

Raw BF16 source features are read without backbone inference. All original causal steps through each supervised endpoint contribute to state rollout, including masked steps. Supervised Prefix endpoint pools use exactly the control's retained-endpoint floating-point computation. Temporary CPU tensors are released with each worker; all reusable source/transfer features remain intact.

A startup-only slice/list compatibility error was corrected before any fit completed. Its archived logs are retained privately. The final worker hash and the successful model gate bind every candidate. Resource admissions and controller fixes are execution changes and do not change the science contract.
