# Domain-specific Delta memory pilots

Test whether changes in step features and event predictions distinguish new errors from persistence and recovery. Qwen frozen generator features reflect original text. Filter rows by ordered retained IDs before all state updates. Never input labels.

| Configuration | Training data |
|---|---|
| Control current-step WD 0.01 | Archived selected model |
| Step and causal innovation (diagnostic only) | Own domain |

| Training parameter | Value |
|---|---|
| Layer | 47 |
| Split and training seeds | 43 and 42 |
| Inputs | Within-step exponential pool, prior exponential state, deviation from that state |
| Heads | Direct Step and Prefix logits, equal marginal BCE |
| EMA | Rate 0.25, zero at trajectory start, TRAIN-only per-domain feature statistics |
| Adam | LR 0.0003, WD 0.01, 1024 positions, epochs 1, 2, 4, 8, 16 |
| Screening | VAL only. No TEST. |

Require at least +2 pp overall AUROC for both tasks and all three domains, no pre-error loss and positive post-error gains. Compare to the WD 0.01 current-step model. Only diagnostics if no configuration passes.

The tables below specify exploratory validation screens. A checkpoint is eligible only when both tasks preserve pre-error AUROC and improve post-error AUROC. Among eligible checkpoints maximize the smaller of the two overall gains. No model replay (waived by instruction).

## Cross-fitted history (diagnostic only)

| Configuration | Readout |
|---|---|
| Fold mean | Per-domain linear Step and Prefix scores |
| Local | Own-domain boosted tree on causal score histories |

| Training parameter | Value |
|---|---|
| OOF | Five folds by sample, one sample per question. Normalize from fit folds only |
| Adam | 0.001 LR, 0.01 WD, batch 256, epochs 1, 3, 6, 10 |
| Features | L47 scores, causal lags, running means, maxima, EMAs, retained positions and lengths |
| Trees | 7 or 19 leaves, 30 or 100 iterations, 0.08 rate, L2 5, min leaf 80 |
| Tree logit weight | 0.5 or 1 |

No TEST. Whole trajectories stay in one fold. Cross-fitted scores are diagnostic only. Only one detector per model-domain pair is eligible.

## Token views

| Configuration | Retained step reads |
|---|---|
| Boundary and distribution | First, last, mean, standard deviation and coordinatewise maximum |

Use layer 47 on TRAIN and VAL. Compute within each retained span, using FP32 arithmetic and FP16 temporary storage. Keep inputs on the same private Pod. No extra generation.

## Multi-view cross-fitting (diagnostic only)

| Configuration | Input |
|---|---|
| Individual | One of six retained-step views |
| Mean | Average logits excluding the first-token view |
| Local stack | Per-domain causal tree |

| Parameter | Value |
|---|---|
| Linear models | Same five-fold settings as above, independent fits per view |
| Tree | 90 iterations, 11 leaves, min leaf 50, LR 0.08, L2 4 |
| Score | Tree or equal blend with mean logits, VAL only |
All eligible detectors use one domain only. Earlier cross-domain diagnostic fits are excluded. The reproduction scripts omit these ineligible branches. The original independent fits use their own seeded optimizer and TRAIN statistics.

## Per-domain Delta filter

| Configuration | Input to all three heads |
|---|---|
| Control | Current step |
| Delta | Current step and signed difference from prior EMA |
| Magnitude | Delta plus absolute difference |

| Parameter | Value |
|---|---|
| Layer and memory | 47, EMA rate 0.25, no difference at the first retained position |
| Initialization | From scratch per domain, added input weights zero |
| Training | Adam 0.001, WD 0.01, full trajectories totaling at least 512 positions except the last batch |
| Loss | Marginal Step and Prefix BCE, detach Step in the state update |
| Precision | FP16 cached inputs, FP32 compute |
| Epochs screened | 1, 2, 4, 8, 12, 16 on VAL only |

A single detector per model-domain pair. No inter-domain weights, statistics or samples. Check parallel recurrence values and gradients against serial updates before training.

## Single detector with within-step contrasts

| Configuration | Additional inputs |
|---|---|
| Contrast | Mean minus exponential, last minus first, token standard deviation |
| Memory | Contrast plus an event vector updated by a Step-gated delta rule |

| Parameter | Value |
|---|---|
| Contrast scaling | Each view has 15% of current-step RMS on its own TRAIN split |
| Memory | Detached three-event probabilities as values, detached Step probability as update rate, zero initial state |
| Reader | Zero-initialized linear map of prior state and its product with current events, LR 0.01, WD 0 |
| Remaining settings | Same per-domain Delta filter protocol, epochs 1, 2, 4, 8, 12 |

## Multi-rate event memory

| Configuration | Objective |
|---|---|
| Event | Two marginal BCE terms |
| Balanced | Increase Step positive weight to 4 |
| Within | Add 0.1 times mean pairwise logistic loss for positive vs negative positions in the same trajectory and task |

| Parameter | Value |
|---|---|
| Event memory | Delta updates of detached local event probabilities at rates 0.75, 0.2 and 0.025 |
| Readout | Previous memories and their products with innovations, zero-initialized linear map, LR 0.025, no decay |
| Domain-specific local heads | FP32 exponential inputs, LR 0.001 and WD 0.01 |
| Remaining settings | Same 512-position whole-trajectory protocol, epochs 1, 2, 4, 8, 12 |

## Depth-specific event inputs

| Domain | Current input | Second depth |
|---|---:|---:|
| Logic | 47 | 49 |
| Fact | 47 | 53 |
| Science | 47 | 32 |

Keep L47 for the new-error signal and test a separate depth for changes in Prefix state. Depths are fixed from the earlier within-domain VAL screen. Use the top prior Prefix layer in Logic, a distinct runner-up in Fact, and a layer in both Prefix and post-error shortlists in Science. No transfer of parameters or labels.

| Configuration | Filter |
|---|---|
| Split | Standard filter with separate Step and event depths |
| Duration | Track fresh unresolved, persistent unresolved and recovered mass. Separate correction probabilities for fresh and persistent errors |
| Difference | Duration plus a linear Step residual on one quarter of the between-layer difference |

| Parameter | Value |
|---|---|
| Optimization | FP32, Adam 0.001, WD 0.01, 512 retained positions in whole trajectories |
| Validation | Epochs 1, 2, 4, 8, 12. Same Step and Prefix BCE. No TEST |

New errors and re-entry enter the fresh state. Unresolved errors that survive one transition enter the persistent state. Tying the two correction probabilities recovers the standard recursion, checked for values and gradients.

The first reduced-precision matrix check exceeded tolerance before training. Run depthfull.py with TF32 disabled and identical tolerances for the duration experiment.

## Step objectives with multi-rate memory

| Configuration | Step objective |
|---|---|
| Focal | Focal loss with exponent one |
| Hard | BCE plus 0.05 times batch positive-negative logistic loss |
| Strata | Same auxiliary term with equal weights for pre- and post-error negatives |

Use the event configuration above, including its optimizer, seeds, stopping grid and Prefix loss. An empty pair set contributes zero. History labels define training targets for pairwise loss only. Train one independent detector per domain. No cross-domain examples or averaging.

## Substep evidence

| Configuration | Step signal |
|---|---|
| Localized | Smooth maximum over eight within-step bin readouts |
| Change-sensitive | Also read each bin relative to its predecessor |

| Parameter | Value |
|---|---|
| Representation | Eight ordered token-bin means per retained step at layer 47. For fewer than eight tokens use repeated singleton bins |
| Selection | VAL only, no cross-domain data or cross-fold averaging |
| Detector | One three-head filter per domain. Reset substep differences at step boundaries |

Use the same 512-position trajectory and BCE protocol with FP16 inputs and FP32 compute. Adam 0.001, WD 0.01, VAL at epochs 1, 2, 4, 8 and 12. Each head adds a log-mean-exp residual over the eight bins. Zero-initialize projections of bin minus pool (scale 0.3) and, in motion only, adjacent bin differences (scale 0.15).

## First Prefix transition without a positive Step

In TRAIN, 28 Logic, 36 Fact and 100 Science trajectories first reach a positive Prefix without any positive Step so far. The analogous VAL counts are 10, 10 and 26. At these first transitions the original step IDs are contiguous. The count concerns observed labels and does not establish why they differ. An initial ID-gap check inadvertently pooled all splits including TEST labels. That aggregate was discarded and the check recomputed separately on TRAIN and VAL. No TEST prediction or TEST-based selection.

| Configuration | Objective |
|---|---|
| Indirect | Add a clean-to-unresolved transition when no new Step error is predicted |
| Direct | Also supervise this head on negative Steps with no previous positive Prefix |
| Decouple | Direct plus the Step pair loss above |

| Parameter | Value |
|---|---|
| New transition | Linear sigmoid, weight zero, bias -6 at initialization |
| Update | Add (1-q) times clean probability times the new transition to unresolved mass. Keep recovered update unchanged |
| Training | Adam 0.001, WD 0.01, L47 FP32, batch target 512 positions, epochs 1, 2, 4, 8, 12 |

Use label values only in objectives and metrics. Check reduction and serial gradients before fitting.

**Status** VAL screen completed. No checkpoint reached the target. No TEST evaluation. [Results](result/RESULTS.md)
