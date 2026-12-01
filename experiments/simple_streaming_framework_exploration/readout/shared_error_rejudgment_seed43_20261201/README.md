# Shared historical-error rejudgment



Recompute whether each candidate historical step's error remains unresolved in the currently visible reasoning. One shared candidate-conditioned attention and linear reader produces all current and historical logits. Compare the original three-state CE with CE plus recovery supervision; only lambda differs.



| Configuration | Reader | Recovery loss | Status |

|---|---|---|---|

| NoRecovery | Shared raw-token attention, rank16 | lambda=0 | Independently CPU accepted |

| Recovery1 | Identical shared raw-token attention | lambda=1 | Independently CPU accepted |



Every original historical step is a candidate, including excluded-supervision steps. The candidate query is its end-token feature; keys and linear scalar values come from all reasoning tokens visible through the current target endpoint. No true history label enters the reader or chooses candidates. Historical maximum excludes the current candidate. First original step uses a direct conditional Prefix head, retaining ordered valid three-state probabilities. Recovery loss averages softplus over historical candidates, then averages only current positions with Prefix0 and a nonempty history; it is zero for an empty eligible batch. Both arms start with identical parameters and sample order and retain independent optimizer/RNG/selection. Features may be shared without sharing fits.



| Training parameter | Value |

|---|---|

| Data | Corrected Qwen whole-question seed43 random6:2:2 |

| Domains / candidates | Logic / Factuality; layers 1-64 each arm |

| Batch | 256 shuffled supervised positions |

| Optimizer | Adam, lr0.001, wd0.0001 |

| Seed / maximum epochs / patience | 42 / 100 / 10 |

| Attention | Q/K dimension16, raw5120D values with one shared linear readout; no topk, dropout, position bias or history-label inputs |

| Precision | Frozen BF16 bank, FP32 computations/master parameters |

| Selection | Joint VAL mean AUROC, then AP, then lower marginal BCE |

| TEST | Frozen selected checkpoint once per arm/domain |



## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| NoRecovery |  |  | 86.46 |  | 84.28 |
| Recovery1 |  |  | 84.57 |  | 84.36 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| NoRecovery |  |  | 80.90 |  | 87.08 |
| Recovery1 |  |  | 79.92 |  | 87.80 |

All 256 independent fits and four frozen TEST evaluations passed saved-array CPU acceptance. Existing controls were not retrained. Missing cells remain unfinished.

This single-seed, two-domain run measures held-out detector AUROC. Aggregate results alone do not establish the semantics of individual historical candidates.
