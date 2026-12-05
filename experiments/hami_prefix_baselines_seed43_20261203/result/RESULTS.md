# HaMI Prefix: independently accepted results

AUROC (%), on corrected model-specific seed43 partitions. Empty cells are unfinished. Each model/domain is independent; no comparison across generator datasets is implied. Original baseline and Prefix-extension completion counts remain separate.

## Step control (existing baseline references)

These existing HaMI Step acceptances are references only. They were not retrained or counted as new Prefix-extension results.

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 HaMI |  |  | **91.37** | **86.39** |  |
| Gemma-4-31B HaMI |  |  | **90.35** | **90.45** | **88.11** |
| Qwen HaMI |  |  | **90.28** |  | **87.91** |

## Prefix (this extension)

Only the accepted Prefix JSONs in [index.json](index.json) count as completed extension cells.

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS-L8 HaMI |  |  | **93.30** | **88.22** |  |
| Gemma-4-31B HaMI |  |  |  |  |  |
| Qwen HaMI |  |  |  |  |  |

Bold marks the available verified configuration within each model/domain. Own VAL selects layer/checkpoint and the F1max threshold; selected TEST runs once. Publication uses existing saved-prediction CPU acceptances and hashes, with no model replay. Source and validation identities remain in each result JSON.
