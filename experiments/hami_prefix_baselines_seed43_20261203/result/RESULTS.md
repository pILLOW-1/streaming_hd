# Independently accepted current seed43 baselines

AUROC (%). Blank cells are unfinished. Each generator/domain fits independently; thresholds use own VAL, followed by one frozen selected TEST. Original A2 is cancelled; historical JSON records are preserved separately and excluded from these tables.

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 HaMI | **89.10** | **92.61** | **93.30** | **88.22** |  |
| Gemma-4-31B HaMI |  |  | **82.08** | **94.08** | **90.97** |
| Qwen HaMI |  |  |  | **91.05** |  |

Method-specific validation scope is retained in each JSON. In particular, Qwen Multi-hop Streaming Prefix records the directly approved selected-VAL recovery and immutable nonselected-VAL snapshot limitation; do not claim all nonselected VAL predictions were replayed or independently recomputed. Streaming Answer is a CPU derivation from the frozen Prefix scores, with its own Answer VAL threshold and no new fit.
