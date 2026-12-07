# Qwen frozen baseline TRAIN / VAL / TEST comparison

Compare original Streaming and SAPLMA with the accepted fixed-exponential trajectory-batch reference. Each number uses its original accepted selected checkpoint. New detector inference is restricted to missing TRAIN predictions, on CPU FP32. VAL and TEST values are copied from accepted public records, without replay, refitting or reselection.

Streaming and SAPLMA select Step and Prefix independently on their own VAL. The fixed-exponential trajectory-batch model uses a joint Step/Prefix VAL criterion, so its two heads share one selected layer/epoch. This report does not isolate a causal effect of batching or architecture.

|Configuration|Domains|TRAIN status|
|---|---|---|
|Original Streaming / SAPLMA|Math, Science, Logic, Multi-hop, Factuality|6/18 eligible cells independently accepted; remaining TRAIN requires a verified original feature copy|
|Fixed exponential (trajectory batch), reference|All five|Previously completed; no new inference here|

|Evaluation parameter|Setting|
|---|---|
|New fits / layer searches / VAL or TEST forwards / backbone forwards|0 /0 /0 /0|
|Model state|Exact main-table selected checkpoint; CPU FP32; eval mode; checkpoint SHA unchanged|
|Streaming features|Original exponential e/c, original L2 normalization before the linear detector|
|SAPLMA features|Original native retained-Step endpoint h[end-1]; no feature normalization; original saved head|
|Metric verification|Canonical TRAIN ID/label/order/full coverage, saved-prediction SHA, independent float64 rank-sum AUROC|
|Pending source policy|Leave TRAIN blank; preserve available selected checkpoints and original results; no substituted features or regeneration|

AUROC (%). TRAIN is in-sample; VAL was used for selection. Blank TRAIN cells mean pending source admission. Science Streaming Step/Prefix is not accepted in the current main table, so all three splits stay blank. Source existence was checked inside legal CPU allocations; unavailable registered locations are not evidence that every possible copy has been lost.

## Step AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Streaming / TRAIN|81.0563|||93.1517||
|Streaming / VAL|80.3774||91.4290|92.5997|88.9197|
|Streaming / TEST|79.7544||89.2161|92.2710|88.5537|
|SAPLMA / TRAIN|87.3351|||||
|SAPLMA / VAL|81.2810|84.4749|94.2401|92.8042|87.9582|
|SAPLMA / TEST|81.0903|86.3384|88.7251|91.9934|87.9124|
|Fixed exponential (trajectory batch) / TRAIN|83.1468|86.1152|95.8268|96.2081|95.8797|
|Fixed exponential (trajectory batch) / VAL|80.4080|83.4196|94.1400|93.4334|90.0582|
|Fixed exponential (trajectory batch) / TEST|80.5681|85.8362|91.1807|93.7696|90.1062|

## Prefix AUROC

|Configuration / split|Math|Science|Logic|Multi-hop|Factuality|
|---|---:|---:|---:|---:|---:|
|Streaming / TRAIN|67.9513|||93.5681||
|Streaming / VAL|70.1907||85.3567|89.5027|88.1649|
|Streaming / TEST|67.7177||83.9629|91.6443|88.8942|
|SAPLMA / TRAIN|84.1714|||||
|SAPLMA / VAL|66.1856|73.8778|83.9289|88.0661|85.5075|
|SAPLMA / TEST|62.8176|73.8448|83.1755|88.2416|86.5269|
|Fixed exponential (trajectory batch) / TRAIN|79.4090|80.8940|92.1699|93.8773|97.4101|
|Fixed exponential (trajectory batch) / VAL|70.0246|75.7470|85.7443|91.0150|88.5126|
|Fixed exponential (trajectory batch) / TEST|65.3440|77.6651|85.0255|91.0197|89.1424|

## Frozen baseline selections

|Method|Domain|Level|Layer|Selected update / epoch|TRAIN status|
|---|---|---|---:|---:|---|
|SAPLMA|Logic|step|47|original SAPLMA five-epoch selected state|Pending verified source|
|SAPLMA|Logic|prefix|47|original SAPLMA five-epoch selected state|Pending verified source|
|Streaming|Logic|step|51|18|Pending verified source|
|Streaming|Logic|prefix|37|20|Pending verified source|
|SAPLMA|Factuality|step|49|original SAPLMA five-epoch selected state|Pending verified source|
|SAPLMA|Factuality|prefix|51|original SAPLMA five-epoch selected state|Pending verified source|
|Streaming|Factuality|step|51|24|Pending verified source|
|Streaming|Factuality|prefix|51|20|Pending verified source|
|SAPLMA|Multi-hop|prefix|50|original SAPLMA five-epoch selected state|Pending verified source|
|SAPLMA|Multi-hop|step|52|original SAPLMA five-epoch selected state|Pending verified source|
|SAPLMA|Science|step|51|original SAPLMA five-epoch selected state|Pending verified source|
|Streaming|Math|step|51|24|Accepted|
|Streaming|Math|prefix|1|1|Accepted|
|Streaming|Multi-hop|step|51|20|Accepted|
|Streaming|Multi-hop|prefix|64|9|Accepted|
|SAPLMA|Science|prefix|61|original SAPLMA five-epoch selected state|Pending verified source|
|SAPLMA|Math|step|49|original SAPLMA five-epoch selected state|Accepted|
|SAPLMA|Math|prefix|19|original SAPLMA five-epoch selected state|Accepted|

Source: the current [main baseline comparison](../../../../reports/main_result/comparison_random_split_update.md). Fixed reference: [frozen-model split report](../fixed_exponential_trajectory_train_eval_seed43_20261207/README.md). Executable CPU evaluation and saved-only verification are versioned under `code/ours/baseline_split_comparison_seed43_20261207`; set `BASELINE_SPLIT_CONFIG` to the private canonical input-binding JSON. No private paths, prediction arrays, labels, raw features, model weights or credentials are included in this report.

## Source recovery status

A bounded audit of registered alternate copies did not establish a complete admissible original source for the pending TRAIN cells. They remain blank until an existing byte-verified original copy is restored or bound. Shape and dtype alone do not establish equivalence. Accepted TRAIN predictions, original selected checkpoints and VAL/TEST results are unchanged; the recovery audit added no detector inference or training.
