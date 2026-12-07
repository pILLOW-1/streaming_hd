# Cetus Math and Multi-hop trajectory-batch extension

Test complete-trajectory batches for the original previous-state-conditioned Simple Streaming detector on Qwen Math and Multi-hop. The model, fixed exponential representation, CE3, optimizer, initialization and joint validation selection remain unchanged. This extension is separate from baseline135 and HaMI Prefix15; prior cancelled experiments remain cancelled.

Reference: [frozen implementation](https://github.com/pILLOW-1/streaming_hd/tree/444fb277ae1e363efa4226593db8eb4112182fa4/code/ours/previous_state_trajectory_batch_seed43_20261207).

| Configuration | Step | Prefix | Batch |
|---|---|---|---|
| Previous-state conditioned trajectory batch | Original linear raw e head | Two raw c heads with detached own previous prediction | Whole trajectories, >=256 supervised positions, overflow allowed |

| Training parameter | Value |
|---|---|
| Model / domains | Qwen / Math, Multi-hop |
| Candidates |64 independent layers per domain |
| Parameters |15363 |
| Features | Original unnormalized FP32 fixed-exponential e/c; all original reasoning steps |
| Optimizer | Adam, lr0.001, weight decay0.0001 |
| Initialization / split | Training seed42 / corrected-label split seed43 |
| Maximum epochs / patience |100 /10 |
| Selection | Joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Frozen selected TEST once/domain; independent saved predictions |
| Additional model replay | WAIVED_BY_DIRECT_HUMAN |

Each epoch uses np.random.default_rng(42) trajectory order. Complete retained chronological trajectories accumulate until at least256 supervised positions; trajectories are never split, overflow is permitted and the final remainder is retained. Every supervised position appears exactly once. All original intermediate steps participate in recurrence, each trajectory starts with state0, labels never enter forward computation, and each update recomputes only the current batch trajectories' history under current weights.

Cetus reuses the previously accepted full-step local/Prefix sources and the corrected seed43 label contract. Original files remain on their compute nodes; any private staging is COPY ONLY. No generator/backbone re-extraction or RunPod resources. One continuous PBS owner per domain handles all64 independent layers with measured resource admission and full-state continuation.

Status: both domains entered legal GPU allocations. Multi-hop is fitting independent layers in parallel. Math retains its completed first layer and resumes after a conservative resource-reserve guard; the unchanged scientific worker and all completed states are retained. No new-domain result is accepted yet. Finite after-completion callbacks handle exact checkpoint continuation and saved-only independent result publication.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Previous-state conditioned (trajectory batch), this extension | | | | | |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Previous-state conditioned (trajectory batch), this extension | | | | | |

Unfinished cells stay blank. Accepted results will be published independently per domain; no queued or trained-only candidate is reported as accepted.
