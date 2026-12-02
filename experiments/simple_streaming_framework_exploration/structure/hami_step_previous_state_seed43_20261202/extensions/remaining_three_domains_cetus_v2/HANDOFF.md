# Qwen remaining three domains: HaMI Step + previous-state conditioned

Direct human reauthorization supersedes the earlier cancelled single-domain request only through this new run. Run Math, Science and Multi-hop on Cetus, prioritizing completion within one hour of this request. Preserve the cancelled old run and its marker. Existing baseline/HaMI-fixed/previous-state jobs continue. No new RunPod, extra model/seed, new backbone extraction or paid storage is authorized.

## Motivation

Measure transfer of the accepted token-level HaMI Step scorer combined with previous-state-conditioned Prefix to the other three domains. Report domains separately; this extension alone does not establish a mechanism.

| Configuration | Domains | Step | Prefix | Loss | Status |
|---|---|---|---|---|---|
| HaMIStepPreviousState | Math, Science, Multi-hop | Original trainable HaMI token scorer and top-10% probability mean | Fixed exponential .003; g0/g1 mixed by stopgrad(previous own Prefix) | Original CE3 only | Authorized; source and entry audit pending |

## Training parameters and evaluation

| Parameter | Value |
|---|---|
| Model and labels | Same frozen Qwen revision, corrected assets/labels_seed43, whole-question-family Random622 seed43 |
| Layers | 1–64 independently per domain; reuse accepted Logic/Fact without retraining |
| Batch | 256 supervised positions; original full selected token BN membership |
| Optimizer | Adam, lr .001, weight decay .0001 |
| Seed / max epochs / patience | 42 / 100 / 10 |
| Selection | Joint VAL mean Step/Prefix AUROC, mean AP, then lower marginal BCE |
| TEST | One selected frozen evaluation per domain; saved-prediction acceptance; additional independent replay waived by direct human |
| Entry | One continuous PBS entry per domain, measured independent layer concurrency, automatic refill, full-state continuation |
| Time | One-hour target; report measured risk, do not truncate training or change scientific settings |

Token scorer: Linear5120->256, BatchNorm1d256, ReLU, Dropout0.3, Linear256->1. Step q is the mean sigmoid score of stable top floor(0.1*n)+1 tokens. Preserve stable log-mean sigmoid/complement, not mean logits. Both Prefix branches read the original raw fixed-exponential Prefix representation c_t (coefficient0.003). g0 and g1 clone the same Prefix initialization. Let gate=stopgrad(previous own predicted Prefix), first gate0; r=gate*g1+(1-gate)*g0; Prefix=q+(1-q)*r. N/U/R probabilities are q, (1-q)*r, (1-q)*(1-r). No true historical labels in forward. No adapter, learned pooling, GRU/PoE, MIL loss, recovery loss or auxiliary loss.

Before each optimizer update recompute detached gates with current weights, only for the required trajectories and their complete causal original-step prefixes. Historical HaMI scoring uses eval-mode BN/dropout (no BN updates, no dropout RNG draws); the current supervised token batch uses normal training BN/dropout. Do not cache gates across optimizer updates or substitute true Prefix labels. Preserve all original steps, including unsupervised gaps; retained Prefix readouts must match the original native FP32 values. Reconstruct any necessary intermediate original Prefix endpoints only from verified raw sources with the same pooling function. Inference is causal eval-mode with own predictions.

The accompanying worker_reference.py is a RunPod feature/path adapter plus the accepted training loop. Port only the input/environment adapter to established Cetus identities. reader_v2.py freezes the model mathematics. Original numerical gate compares width8/5120 forward and all parameter gradients; reader_host.py/worker_host_reference.py optionally show a bitwise-validated CPU-buffer placement. Memory mapping/chunked eval input staging is allowed when numerically equivalent. Training BN membership must remain the full original selected current-token batch: arbitrary token microbatch BN is not equivalent. Source buffering may be bounded; immutable features are not removed.

## Source admission

Prior inventory did not establish all three domains complete raw token banks. Math previously verified only10 raw layers; Science64 raw layers, Multi-hop raw coverage must be checked fresh. Audit durable raw indices/receipts and actual producing-node paths first. Reuse the existing HaMI Step + fixed Prefix three-domain source/recovery chain; avoid duplicate extraction, copying, or fits. A pooled vector is not a token bank. Verify model/tokenizer revisions, corrected split identities, trajectory IDs, original-step spans/endpoints, layer/token coverage, dtype, file bytes/SHA and consumers. Do not interpret missing locations as moved/deleted/recovered without evidence. Keep originals on producer nodes; migration is COPY ONLY and destination coverage/bytes/SHA must pass before use. If no verified raw source is recoverable, return the exact gap and a minimal resource/storage plan before starting new backbone extraction. Do not silently change token ranges, use older labels, or create a fresh split.

## Entry, resources and continuation

Create the dedicated durable run from configuration.json before any execution; run payloads from the matching /scratch/u26487468 path and sync records/logs/results promptly. Reuse the existing validated hash-pinned bounded-I/O wrapper. PBS stdout/stderr must stay small control channels; never bulk tensors/archives through PBS/TM/pbsdsh. Dedicated logs: total64MiB, segments8MiB; no whole-process RLIMIT_FSIZE. Changed transport/wrapper requires a bounded pure-CPU PBS canary with real scheduler exit, actual delivered OU/ER bytes and mail checks; unchanged verified wrapper does not need another canary. Source producer/consumer failure, truncation and timeout must fail nonzero without stdout fallback.

Audit all legal compatible queues/nodes, physical GPU idleness, ACL/reservations/release times, measured VRAM/CPU/RAM and original-source/staging/IO+compute costs. Prefer the smallest sufficient placement expected to finish first; do not bypass PBS or user limits. Keep current Science, baseline, holds/cancelled and unrelated faithful_lrm work intact. Submit one domain/configuration entry processing64layers continuously, not one entry per layer. Start only source-ready candidates. Preserve full optimizer/BN/RNG state and unique layer ownership. Resource admission must count all actual fit processes, including reparented/adopted workers, not only current controller children. Pin each layer's actual worker/feature-buffer implementation and charge its measured peaks; never budget an existing GPU-resident entry as a host-buffer fit. Full-fit locks are a second protection, not a substitute for correct ownership. Stop duplicates only when proven waiting launchers; preserve healthy training. Scope exactly64 unique candidates and one TEST per domain.

## Records and publication

Publish each independently accepted domain result under the same parent result/HaMIStepPreviousState, update its result/index and the existing five-domain Step/Prefix tables. Include existing Streaming, Best baseline, fixed exponential, previous-state and HaMI Step+fixed Prefix controls as saved-reference-only comparisons; do not retrain accepted controls. Leave unfinished metrics empty. Main framework README stays through fixed exponential; no A2/ours wrapper rows. New native Cetus source/config and gate hashes must be versioned in the code workspace before fits; preserve the original RunPod source freezes and accepted Logic/Fact results. Normal Git commit/push, canonical safe fast-forward, verify HEAD/origin/main/actual remote; never reset/overwrite unique work or force push. Share only source/numeric/status/path/hash receipts, no raw samples/feature banks/weights or private Cetus source/manual export to parent. All source feature trees and full seed42 backup remain protected.

Return a compact receipt: durable run path, raw source gates/gaps, actual PBS ID/dependencies/holds, running layers/resource peaks/throughput, frozen selection/onceTEST, independent saved-prediction/full-state validation, actual output sizes/mail, and normal publication commit. No new chats, agents, services or monitors. Ordinary authorized setup, read-only audit, legal submission/continuation and validation do not require repeated conversational approval.
