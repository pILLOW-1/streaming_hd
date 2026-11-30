# Independently accepted baselines on corrected seed43 labels

AUROC (%). Blank cells are incomplete. Each generator has its own dataset; bold compares methods within the same generator/domain using full precision.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 Streaming |  |  | **90.82** |  | **84.79** |
| Gemma-4-31B Streaming | **85.51** |  | **87.35** | **87.51** | **86.60** |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 LLM-Check |  |  | 87.37 | **71.24** |  |
| DS-L8 Streaming |  |  | **94.13** |  | **76.72** |
| Gemma-4-31B ICR Probe |  |  |  | 84.56 | 83.85 |
| Gemma-4-31B SAPLMA |  |  |  | 84.45 |  |
| Gemma-4-31B Streaming | **87.71** |  | **83.56** | **93.47** | **88.77** |

