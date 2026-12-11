# Independently accepted current seed43 baselines

AUROC (%). Blank cells are unfinished. Each generator/domain fits independently; thresholds use own VAL, followed by one frozen selected TEST. Original A2 is cancelled; historical JSON records are preserved separately and excluded from these tables.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Qwen Global Mean | 58.60 |  |  | 71.79 |  |
| Qwen SAPLMA | **81.09** | 86.34 |  | 91.99 |  |
| Qwen Streaming | 79.75 | 86.18 |  | 92.27 |  |
| Qwen HaMI |  | **87.01** |  | **92.87** |  |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Qwen HaMI |  |  | 81.83 |  | 87.02 |
| Qwen Global Mean | 67.42 | 73.98 |  |  |  |
| Qwen ICR Probe |  | 73.23 |  | 80.59 |  |
| Qwen LLM-Check | 64.85 | 71.23 |  | 73.83 |  |
| Qwen SAPLMA | 62.82 | 73.84 |  |  |  |
| Qwen Streaming | **67.72** | **75.66** |  | **91.64** |  |

## Answer

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Qwen Global Mean | **93.77** | **76.02** |  | **85.35** |  |
| Qwen Streaming | 81.57 |  |  | 81.24 |  |

Method-specific validation scope is retained in each JSON. In particular, Qwen Multi-hop Streaming Prefix records the directly approved selected-VAL recovery and immutable nonselected-VAL snapshot limitation; do not claim all nonselected VAL predictions were replayed or independently recomputed. Streaming Answer is a CPU derivation from the frozen Prefix scores, with its own Answer VAL threshold and no new fit.

## Preserved historical archive

# Previously completed joint A2 on seed43

AUROC (%). Incomplete cells stay blank. These are existing saved results, with no new A2 training.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Qwen joint A2 | **78.43** | | | | |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Qwen joint A2 | **60.94** | | | | |
