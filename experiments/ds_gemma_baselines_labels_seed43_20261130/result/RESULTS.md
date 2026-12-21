# Independently accepted current seed43 baselines

AUROC (%). Blank cells are unfinished. Each generator/domain fits independently; thresholds use own VAL, followed by one frozen selected TEST. Original A2 is cancelled; historical JSON records are preserved separately and excluded from these tables.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 Global Mean | 65.85 | 62.05 | 81.07 | 72.62 | 77.52 |
| DS-L8 HaMI |  | **87.63** | **91.37** | 86.39 | 82.69 |
| DS-L8 SAPLMA | 85.29 | 87.10 | 90.96 | 84.26 | 83.27 |
| DS-L8 Streaming | **85.88** | 87.50 | 90.82 | **87.17** | **84.79** |
| Gemma-4-31B Global Mean | 72.72 | 68.75 | 76.66 | 77.92 | 78.86 |
| Gemma-4-31B HaMI | **88.20** |  | **90.35** | **90.45** | **88.11** |
| Gemma-4-31B SAPLMA | 86.02 | **83.29** | 88.81 | 89.34 | 84.98 |
| Gemma-4-31B Streaming | 85.51 | 80.95 | 87.35 | 87.51 | 86.60 |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 Global Mean | 89.09 | 92.47 | 93.98 | **86.63** | 70.78 |
| DS-L8 ICR Probe | 85.60 | 91.01 | 90.29 | 84.14 | 57.57 |
| DS-L8 LLM-Check | 84.25 | 90.25 | 87.37 | 71.24 | 67.74 |
| DS-L8 SAPLMA | 87.70 | 91.28 | 93.26 | 86.40 | 75.68 |
| DS-L8 Streaming | **89.73** | **92.59** | **94.13** | 86.61 | **76.72** |
| Gemma-4-31B Global Mean | **88.95** | **78.95** | **84.31** | 93.04 | 88.62 |
| Gemma-4-31B ICR Probe | 83.40 | 75.59 | 79.10 | 84.56 | 83.85 |
| Gemma-4-31B LLM-Check | 83.38 | 74.42 | 77.90 | 75.37 | **90.42** |
| Gemma-4-31B SAPLMA | 86.98 | 77.59 | 81.71 | 84.45 | 84.68 |
| Gemma-4-31B Streaming | 87.71 | 78.90 | 83.56 | **93.47** | 88.77 |

Method-specific validation scope is retained in each JSON. In particular, Qwen Multi-hop Streaming Prefix records the directly approved selected-VAL recovery and immutable nonselected-VAL snapshot limitation; do not claim all nonselected VAL predictions were replayed or independently recomputed. Streaming Answer is a CPU derivation from the frozen Prefix scores, with its own Answer VAL threshold and no new fit.

DS-L8 Factuality HaMI: the unchanged GPU-trained, own-VAL-selected checkpoint was evaluated on selected TEST once in CPU FP32. No TRAIN or VAL inference was replayed for finalization or publication.
