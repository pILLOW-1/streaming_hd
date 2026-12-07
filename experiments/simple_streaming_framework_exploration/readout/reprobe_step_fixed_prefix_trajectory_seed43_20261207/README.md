# ReProbe Step with fixed-exponential Prefix and trajectory batches

Motivation: test whether a step-local Transformer can extract error evidence before token aggregation, while preserving the fixed-exponential Prefix and trajectory-batch control. This is an architecture adaptation, not a full reproduction of the paper training recipe.

| Configuration | Step | Prefix | Batch |
|---|---|---|---|
| ReProbe Step + fixed Prefix |512-dimensional,1-layer,16-head step-local Transformer; masked mean; MLP | Original fixed-exponential raw pool and linear head | Complete trajectories, at least256 retained positions, overflow allowed |

| Training parameter | Value |
|---|---|
| Model / domains | Qwen Logic, Fact, Science |
| Candidates |64 independent LLM layers per domain |
| Optimizer | Adam lr0.001,weight decay0.0001 |
| Seed / epochs / patience |42 /100 /10 |
| Objective | Original unweighted three-state CE |
| Step internals | Linear5120to512; post-LN Transformer16heads/FF2048/GELU/dropout0.1; masked mean; Linear512/LN/GELU/dropout0.1/Linear1 |
| Precision | FP32 master weights; BF16 Step, explicit FP32 retries for8 failed candidates; original Prefix FP32 |
| Selection | Joint VAL mean Step/Prefix AUROC,AP,lower marginal BCE |
| Evaluation | Frozen selected TEST once/domain, saved-only independent acceptance |
| Resources | At most4 GPUs,total3.56USD/hour,at most1hour,immediate shutdown |

No raw-feature standardization or normalization is added. Only tokens inside each current step enter the probe attention. Prefix pooling still includes the full causal visible history. Source features are copied/read, never moved or removed. The original3600GB network volume is not expanded. The initial task-private container cache was retired before its first optimizer update because measured writeback blocked loading. Raw BF16 tokens use GPU banks and CPU RAM overflow: up to8GiB normally,2GiB for later Logic fits, and4–5GiB for later Science fits on the32GiB card. Fixed Prefix pools remain FP32 on GPU. Full bank hashes verify bit-preserving copies. Later fits use ordered, bounded prefetch of at most4 records, initially512MiB; final byte-budgeted queue uses256MiB, with an oversized trajectory read alone to overlap original-source reads; row order, batches and gradients are unchanged. Original feature trees are retained. Later candidates use aligned bounded direct reads after four-card bitwise checks at unaligned headers, interior ranges and EOF; current trained fits are not restarted. Whole-layer hash checks remain mandatory. Small read-window benchmarks are not whole-experiment throughput measurements. Deterministic length-sorted Step microbatches accumulate gradients without changing trajectory optimizer-batch membership or adding updates. Extra independent model replay is WAIVED by direct human instruction.

Frozen official reference: ReProbe/ReProbe fac0c16da74d55f71cc9fa469cc08e88c9604ee4. This run follows the paper's single linear projection and step-local form, with the parent's64-layer search,loss and optimizer; it does not use the official full-context claim projection MLP,entity embeddings or BCE recipe.

Status: stopped at the approved one-hour cap. Logic and Fact are independently accepted; Science is incomplete (5/64 candidate layers, no TEST). All four owned cards were already absent at59.8805minutes; the later confirmation timestamp is not compute duration.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) |80.57|85.84|91.18|93.77|90.11|
| ReProbe Step + fixed Prefix (trajectory batch) | | | | | |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) |65.34|77.67|85.03|91.02|89.14|
| ReProbe Step + fixed Prefix (trajectory batch) | | | | | |

## Numerical handling and execution limits

BF16 gradient failures affected Logic49,52,53,54,61 and Fact52,55,56. Logic49 also had overflowed Adam second moments in its last saved optimizer state, so it was not resumed from that state. Original failed attempts were archived; only failed layers were retried from seed42 with FP32 Step computation and unchanged Adam hyperparameters, loss, batches and early stopping. Each retry checks finite gradients before the update and finite Adam state before checkpointing. Selected TEST precision matches the selected candidate. This is a documented mixed-precision experiment; it does not establish that the full ReProbe recipe fails.

Science completed layers1,2,4,6,7. Layer9 has saved full-state checkpoint files requiring restore-time validation; layers still loading had no optimizer state. Raw token and pooled sources were retained on the existing network volume. Science8 was held before any optimizer update to free space for failed-candidate recovery; no Science TEST was run. No paid continuation is authorized. See [execution status](result/EXECUTION_STATUS.json).

## Verified results

[Results](result/RESULTS.md). Status: PARTIAL_INDEPENDENTLY_ACCEPTED.
