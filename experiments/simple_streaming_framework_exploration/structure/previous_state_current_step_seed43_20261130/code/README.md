# Previous state + current-Step input source

The only structural change from the accepted previous-state-conditioned control is that both conditional Prefix linear heads read the literal concatenation [c;e]. Step head, detached own-history recurrence, loss, optimizer, position batches and selection protocol remain unchanged.

The control Step weights and both conditional heads c weights/bias are initialized identically at seed42. Added e columns start at zero to preserve initial predictions; branches remain untied. Parameters:25603 versus15363. Added input and capacity are not separately isolated.

worker.py recomputes current-parameter own-state gates before every shuffled256-supervised-position update. It uses every original causal step, with exact original retained-endpoint pools. The sequential FP32 GPU scan is checked bitwise against a separate step-by-step recurrence. Gates check initial control equivalence, zero added columns, nonzero new-input gradients, resets, detached history, probability normalization and finite gradients.

controller.py uses measured peaks, disjoint layer claims and automatic per-slot refill. A shared-volume lock creation race initially left card1 idle. The fix opens existing locks first, retries creation visibility and adopts healthy detached fit processes during dispatcher recovery. No healthy fit was stopped or duplicated. The scientific worker did not change; original and corrected dispatcher hashes are retained privately.

accept_saved.py independently checks saved candidate/checkpoint/VAL hashes, VAL ranking, thresholds, TEST IDs/labels/coverage and metrics without model inference. diagnose_saved.py uses those same saved TEST predictions for the established history/state diagnostics.

Native Python dependencies are frozen in native_reference/ and its manifest. Runtime imports the retained source binding /workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code; this historical path is not the configuration name. PyTorch2.8.0+cu128, Triton, scikit-learn1.7.2, RTX4090. No backbone forward. Private SPLIT.json and runtime arrays/checkpoints are excluded from Git. Split view61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac matches corrected full-family43 eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2.

Follow-up and teardown remain in the local chat; accepted results/source synchronize normally. All source/transfer features and the original network volume are retained.
