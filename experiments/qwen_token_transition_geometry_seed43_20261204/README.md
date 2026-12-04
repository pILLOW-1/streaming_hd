# Qwen token-level transition geometry

Motivation: inspect existing raw token hidden states around Step and Prefix label transitions, separating ordinary reasoning motion from transition-associated motion. Labels identify a transition-containing Step, not an exact error token.

| Analysis | Model | Domains | Source | Status |
|---|---|---|---|---|
| Token transition windows | Qwen | Logic, Factuality, Science | Existing RunPod network volume | First pass complete; aggregates returned; CPU deleted and absence verified |
| Token transition windows | Qwen | Math, Multi-hop | Original Cetus producer nodes | First pass complete; all CPU jobs exited 0, mail n, delivered stdout 262 B and stderr 0 B |

| Parameter | Frozen setting |
|---|---|
| Labels | Corrected canonical question-family seed43 |
| Splits | TRAIN exploratory; VAL replication; reported separately |
| Depth | Existing Streaming VAL-frozen layer, independently for each domain and task; never select layers using geometry results |
| Events | Step and Prefix independently, 0→1 and 1→0; only original-adjacent labeled steps |
| Token windows | First pass: start- and end-aligned curves, offsets -64 through +64; all adjacent reasoning-token metrics computed once per trajectory/layer |
| Primary distances | Adjacent-token cosine distance, relative L2, log norm ratio |
| Additional geometry | Pre-interval anchor distances, displacement direction, full-Step phase curves and recovery-cycle return are not included in this first pass |
| Controls | First pass: 00/11 non-transition boundaries, aggregated separately; unmatched descriptive controls, not a matched or causal contrast |
| Dependence | Deduplicate overlapping token metric computation; equal-weight trajectories. Family-cluster uncertainty intervals not computed in this first pass |
| Interpretation | Raw hidden states are not Step/Prefix pooled representations. At the same token the vector is the same; Step/Prefix analyses differ by label grouping. Step1→0 alone is not evidence of Prefix recovery. |
| Compute | CPU analysis of existing features; no model inference, fitting or TEST replay |

Raw vectors and position-level diagnostics remain private. Aggregate figures and numeric summaries will be published after independent validation. No mechanism conclusion or unified motivation update is pre-authorized by a geometric contrast.

[Results and figures](result/RESULTS.md). This is a completed descriptive first pass, with the limitations in [REVIEW.md](REVIEW.md).

| Domain | Step layer | Prefix layer | Selection status |
|---|---:|---:|---|
| Logic | 51 | 37 | Existing seed43 Streaming FROZEN records |
| Factuality | 51 | 51 | Existing seed43 Streaming FROZEN records |
| Math | 51 | 1 | Accepted Streaming result selection |
| Multi-hop | 51 | 64 | Accepted Streaming result selection |
| Science | 51 (SAPLMA) | 50 (Global Mean) | Human amendment: use each task's best accepted baseline; each layer was selected on VAL |
