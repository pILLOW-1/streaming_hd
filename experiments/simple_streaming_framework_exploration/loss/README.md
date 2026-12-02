# Loss exploration

Controlled loss changes to Simple Streaming.


Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED. Completed: Logic, Factuality. Pending: none. Each completed domain has64 verified candidates and one frozen selected TEST.
| g1_pairwise_rank_seed43_20261202 | Previous-state conditioned with g1-only batch U/R pairwise ranking | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](g1_pairwise_rank_seed43_20261202/result/RESULTS.md) |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | **92.27** | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | **92.27** | 88.55 |
| Simple Streaming (fixed exponential) | | |90.44| |90.19|
| Simple Streaming (previous-state conditioned) | | | **91.19** | | **90.36** |
| Simple Streaming (g1 event supervision) |  |  | 90.78 |  | **90.36** |
| Simple Streaming (g1 pairwise U/R ranking) |  |  | 90.66 |  | 90.32 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | | |84.04| |89.00|
| Simple Streaming (previous-state conditioned) | | |84.88| | **89.77** |
| Simple Streaming (g1 event supervision) |  |  | **85.17** |  | 89.18 |
| Simple Streaming (g1 pairwise U/R ranking) |  |  | 84.06 |  | 89.30 |

Missing cells remain empty. Main framework tables remain fixed-exponential only. No motivation-document adoption or mechanism conclusion.
- [Simple Streaming (g1 event supervision)](g1_event_aux_seed43_20261201/README.md) — Qwen Logic/Fact independently accepted.
