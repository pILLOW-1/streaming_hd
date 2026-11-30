# Baselines on corrected seed43 labels

Measure the existing Streaming baseline on the accepted corrected labels, independently for every generator/domain. The full pool is split by question family with random seed43 before detector training. This is an exploratory split of previously inspected data. Only independently accepted TEST outputs appear in [the results](result/RESULTS.md); missing cells stay blank. No proposed method or A2 is introduced.

| Configuration | Eligible native layers | Hidden width | Readouts |
|---|---:|---:|---|
| DS-L8 Streaming | 1–32 | 4096 | original local_exp / global_exp |
| Gemma-4-31B Streaming | 1–60 | 5376 | original local_exp / global_exp |

| Training parameter | Step | Prefix |
|---|---|---|
| Initialization / RNG | original linear detector; seed42 | original linear detector; seed42 |
| Initial optimizer | observed LBFGS, lr1, max100, strong Wolfe | LBFGS, lr1, max100 |
| Initial regularization | original coefficient1e-4 | original coefficient1e-4 |
| Subsequent optimizer | none | AdamW lr0.001, weight decay0.01 |
| Subsequent budget | accepted updates from the original search | 20 epochs, batches of64 trajectories |
| Teacher | none | own frozen selected Step detector |
| Layer / weight selection | complete own VAL AUROC, then AP; strict unique global winner | same |
| Operating threshold | own VAL F1max; precision/largest-threshold ties; score>threshold | same |
| TEST | selected frozen detector once | selected frozen detector once |

The original training objectives and native readout rules are retained. Compatible immutable feature banks are reused with position and byte-hash checks; machine paths, raw samples and weights are excluded from this publication. Independent validation uses saved full VAL/TEST predictions and CPU metric calculations without detector replay. Each result records the model-specific assignment, immutable dataset revision, selected checkpoint and prediction hashes.

## Additional independently accepted baselines

The result index also records SAPLMA, ICR Probe and LLM-Check configurations as they pass independent saved-prediction validation. ICR uses the original probe over native attention components; its recorded layer0 identifies that probe input, with the feature width retained in each result. LLM-Check preserves its own VAL-selected layer and score sign. These configurations retain their original training/scoring recipes; the Streaming parameter table above applies only to Streaming. Each result binds its model-specific seed43 assignment and frozen scientific source contract. No detector or backbone replay was used for publication.

## Current independently accepted seed43 baseline results

The [result index](result/index.json) and [tables](result/RESULTS.md) contain only completed configurations, with method-specific immutable source, selection, threshold and validation scope in each JSON. Streaming, Compact, ICR Probe and LLM-Check retain their own recipes. Original A2 execution is cancelled; existing archive files remain historical. No inference was repeated for publication.
