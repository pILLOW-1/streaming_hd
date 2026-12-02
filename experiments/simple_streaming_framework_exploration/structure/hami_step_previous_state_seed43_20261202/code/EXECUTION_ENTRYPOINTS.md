# Execution record

The active experiment root is `structure/hami_step_previous_state_seed43_20261202`.

| Entry | Role |
|---|---|
| `worker.py`, `reader.py` | Original loop-based HaMI pooling and independent layer training |
| `worker_v2.py`, `reader_v2.py` | Numerically validated vectorized top-k; same model and training contract |
| `worker_host.py`, `reader_host.py` | Same vectorized model with ephemeral BF16 token buffers in pinned host RAM |
| `controller.py` through `controller_v4.py` | Preserved dispatch history; v4 accounts for every actual fit and pinned worker implementation |
| `local_ops.py` | Recorded local setup and initial launch, executed from the research workspace root |
| `local_host_control.py`, `local_restore_controller4.py` | Recorded one-time resource admission continuations |
| `local_check.py`, `local_summary.py`, `local_lock_audit.py` | Bounded resource and ownership snapshots |
| `local_return_close.py` | Verified private artifact return followed by owned-card teardown |
| `accept_saved.py`, `local_verify_states.py` | Saved-prediction and full optimizer/BN/RNG/source checks without extra inference |
| `local_finalize.py`, `local_publish.py`, `local_sync_fast.py` | Scoped result records, normal Git publication and safe local index synchronization |

The original `SOURCE_FREEZE.json` remains intact. Additional immutable source versions and resource-control continuations are pinned by the result receipts. The initial `operate.py` is retained within the original preparation snapshot; local execution of this experiment is recorded by the scoped entries above. Native reference files preserve feature provenance and the unchanged objective and pooling functions.

The resource incident and correction are documented in `result/OWNERSHIP_REPAIR_RECEIPT.json`: one Logic candidate had a backward allocation failure; whole-fit locks protected optimization from duplicate launchers. All accepted candidates require independent source/state/prediction validation. The original producing-node feature trees are retained.
