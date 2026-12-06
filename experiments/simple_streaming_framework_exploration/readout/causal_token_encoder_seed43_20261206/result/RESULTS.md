# Causal token encoder

Motivation: learn ordered, detection-specific token interactions over frozen generator features before Step/Prefix readout. This run replaces pooling with a shared causal token encoder; it does not add a previous-state gate or auxiliary loss.

| Configuration | Domains | Status |
|---|---|---|
| Causal token encoder, width64, one layer | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENTLY_ACCEPTED |

| Training parameter | Value |
|---|---|
| Data | Corrected question-family random6:2:2 seed43; native BF16 single-layer Qwen features |
| Encoder | Projection5120to64; one Pre-LN causal Transformer;2heads;FF128;GELU;RoPE10000;dropout0.1;finalLN |
| Parameters |360962; generator frozen |
| Heads / objective | Two independent linear heads, valid N/U/R probabilities, original CE3 |
| Optimizer |Adam lr0.001 wd0.0001; seed42;max100epochs;patience10 |
| Batch | Whole trajectories, target256 supervised positions, allow overflow to retain full trajectories; each trajectory one causal pass per epoch |
| Selection | Joint VAL mean Step/Prefix AUROC, AP, then lower marginal BCE, over64 independent layers/domain |
| TEST | Selected frozen detector evaluated once/domain; independent saved-only ID/label/coverage/AUROC/AP checks |
| Resources | First attempt: at most4 approved4090,3.56USD/hour, hard1hour. Science continuation: one4090 at0.89USD/hour, two fits concurrently, closed immediately after acceptance |

FP32 master weights, BF16 autocast. Full reasoning-token prefixes include original gaps and excluded-supervision steps; no Answer or future tokens enter a target representation. No feature re-extraction. Four-thread native loading is bit-preserving; host RAM is reused across epochs. An I/O controller handover caused log-pipe orphan exits; original completed candidates were preserved and affected full checkpoints restored with exact model/Adam/RNG readback under the equivalent reader. Counts below include only final independent acceptances.

## Step TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|Streaming|79.75||89.22|92.27|88.55|
|Best baseline (saved reference)|79.75|86.34|90.28|92.27|88.55|
|Simple Streaming (fixed exponential)|79.53||90.44|93.52|90.19|
|Simple Streaming (causal token encoder64L1)||86.62|88.08||85.73|

## Prefix TEST AUROC (%)

|Configuration|Math|Science|Logic|Multi-hop|Fact|
|---|---|---|---|---|---|
|Streaming|67.72||83.96|91.64|88.89|
|Best baseline (saved reference)|67.72|73.98|83.96|91.64|89.05|
|Simple Streaming (fixed exponential)|61.34||84.04|90.78|89.00|
|Simple Streaming (causal token encoder64L1)||76.71|83.42||85.59|

## A_pre / A_post

|Domain|Selected layer|Step A_pre|Step A_post|Prefix A_pre|Prefix A_post|
|---|---|---|---|---|---|
|Logic|35|90.52|82.62|91.53|53.65|
|Factuality|47|88.84|82.92|89.96|68.00|
|Science|49|91.54|85.25|94.14|63.80|

A_pre/A_post use the complete fixed positive pool; strictly earlier retained Prefix=1 defines post for both tasks. Missing/unaccepted cells remain empty. Single-seed point estimates do not establish a recovery mechanism or generalization benefit. Additional independent model replay is waived by direct human instruction, not marked PASS.

## First-attempt time-cap closeout (historical)

At the first attempt closeout, the four GPUs stopped before the original one-hour deadline and all four instances were deleted; the existing feature volume is retained. Logic and Fact each completed all64 independent candidates, one frozen TEST, and saved-only independent acceptance. Science completed62/64 candidates; layers62 and64 remain incomplete, so no Science TEST was started and all Science result cells remain empty.

After shutdown, the existing task-scoped S3 environment independently confirmed layer62 mid-epoch15/full epoch14 checkpoints and layer64 full epoch11 checkpoint are present with complete ZIP footers. Only metadata and at most4KiB archive tails were read; full payload SHA was not rechecked and no weights were exported. The checkpoint payload is designed to retain model, Adam, epoch/permutation position and CPU/CUDA/order RNG; that earlier closeout did not authorize new compute. A later direct human request to finish Science authorizes the continuation below.

Container disk capacity was100GB. The final input implementation loads each candidate layer once into host RAM and reuses it across epochs; Science initial loading measured about48–61seconds and single-fit epochs about6–9seconds. Four-thread loading and cache-aware admission were used. Disk occupancy itself is not a throughput target.

## Science full-state continuation

The human requested completion of Science after the first-attempt cap. One4090 (0.89USD/hour ceiling, finite one-hour protection) continues only layers62 and64 concurrently on an83GB host; all62 completed candidates are retained. Layer62 restores the epoch15 mid-epoch permutation/next position615, Adam and CPU/CUDA/order RNG; layer64 restores full epoch11 with the same state components. Frozen worker, encoder, split, configuration and source pins match the saved checkpoints. Selection and the single frozen TEST retain the original protocol.

Science is now COMPLETE_INDEPENDENTLY_ACCEPTED: all64 candidates complete; layer49/epoch7 selected solely by VAL;32,454 TEST positions, one frozen detector evaluation. Step/Prefix TEST AUROC86.6222/76.7136%, A_pre91.5447/94.1418%, A_post85.2478/63.8012%. Saved prediction IDs/labels/coverage, valid probabilities, independent AUROC/AP and decomposition identity pass. The continuation card was deleted and actual account listing confirmed no remaining pods; the feature/checkpoint volume remains. First-attempt closeout above is historical.
