# Selective recovery

Preserve fresh Step evidence. Measure how much history-only risk remains after removing the new-error contribution. Compare it with the previous Prefix risk or a decaying peak. Suppress inherited risk only on a relative decline.

| Configuration | Readout |
|---|---|
| Control | Frozen current-step WD 0.01 |
| Selective recovery | q + (p-q) min(1, (p-q)/((1-q) reference))^a |

| Parameter | Value |
|---|---|
| Qwen Logic, Fact, Science | Layers 48, 47, 47. Split 43, seed 42 |
| Reference | Previous p or decaying maximum of past p or q |
| Decay per retained position | 0, 0.8, 0.95, 1 |
| Exponent | 0.125, 0.25, 0.5, 1, 2 |
| Training | None |

Zero denominator keeps original score. Use ordered retained IDs only. Generator features reflect original text. Labels only for metrics and VAL selection. One shared setting must improve Prefix A_post in each domain and mean overall AUROC with no domain losing more than 0.25 pp overall. Maximize mean A_post among eligible settings. Otherwise stop before TEST. Frozen TEST once on saved scores without replay.

[VAL screen](result/RESULTS.md) rejected all settings. No TEST.
