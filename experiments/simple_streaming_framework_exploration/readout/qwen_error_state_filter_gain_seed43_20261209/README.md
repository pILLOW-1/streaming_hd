# Qwen error-state filter across five domains

Compare a retained-step error-state filter with the best published Qwen baseline for each domain and task. The primary endpoint is a positive TEST AUROC difference in each of the ten cells. The stretch endpoint is a difference above three percentage points in each cell. Record macro averages separately. The ten-hour window starts at 2026-12-08 13:26:59 UTC.

## Configurations

| Configuration | Inputs | Prediction |
| --- | --- | --- |
| Current-step heads | Frozen within-step exponential pools at one layer | Existing Step, correction and reentry heads with a detached Step probability in the state recurrence |
| Multi-layer current-step filter | Existing independently trained layer checkpoints | Combine complementary layer predictions using the VAL protocol below |
| History-conditioned residual | Current retained step and earlier retained steps | Learn a residual for novelty and state transitions, initialized to the current-step readout |
| Token and error-source residual | Eight deterministic token positions per retained step, its full final-token state and the existing exponential pool | Give the Step head an endpoint residual and score directed matches to multiple earlier candidate error steps for Step, correction and reentry |

Only ordered retained original step IDs enter the detector. Generator features preserve the original text. Labels are used for training targets, model selection and scoring. Use the same corrected seed-43 split for all arms. Only aggregate, publishable results and source code belong in the public record.

## Training parameters

| Parameter | Setting |
| --- | --- |
| Training seed | 42 |
| Batch | Complete shuffled trajectories, accumulate to at least 256 retained positions |
| Optimizer for a new residual fit | Adam, learning rate 0.001, weight decay 0.0001 |
| Objective | Step and Prefix marginal binary cross-entropies; Step probability detached in the Prefix recurrence |
| Checkpoint | At most 100 epochs, patience 10; maximize joint VAL AUROC, then mean AP, then lower mean BCE |
| Reference scores | Accepted baseline TEST metrics, recorded only for reporting; baseline weights and TEST predictions are excluded from model selection |

## Selection and evaluation

In each domain, reproduce the archived reference single layer from VAL, checking checkpoint identities and prediction coverage. Evaluate three prespecified layer orders (Step AUROC, Prefix AUROC, joint AUROC) with a deterministic tie break. Try the top 1, 4 and 8 members, equally weighted in probability space. Select both a new-error marginal and a conditional inherited-error probability. Derive the latter from the two no-new-error columns of the saved three-state distribution. The final Prefix probability is the Step probability plus its complement times the inherited-error probability. Also evaluate coherent equal-weight mixtures of whole distributions and the original singleton. Rank candidate detectors by their smaller Step/Prefix VAL AUROC gain over the reference singleton, then mean gain, then fewer unique members. Apply this rule to the prespecified available model families. Check stability across question families on VAL. Freeze one detector per domain before any new TEST evaluation. Compare signed differences with the published Qwen baseline for that task. Report the reached coverage separately when the baseline table has pending cells.

## Status

2 of five domains have independently accepted TEST predictions.

The token arm was added after inspecting the archived three-domain VAL ensemble comparison, before any new TEST evaluation. Train it at the reference domain's existing joint-VAL layer. Use the previous retained step and up to three other past steps with the largest detached original Step probabilities. Each historical step has its own token matching distribution. A zero-initialized output makes the parent checkpoint the epoch-zero candidate. Fit and compare this arm on the same eligible positions. Training never labels a matched historical token or step as the ground-truth error source.

For the token fit, freeze the original three linear heads and train only its endpoint and token residuals. For final selection, let the token model contribute 0, one half, or all of the new-error and conditional inherited-error probability independently; combine with the best VAL-selected pooled detector. Choose among these nine settings by the same two-task rule. For any selected constituent already evaluated under the exact same checkpoint and history policy, reuse its pinned private predictions in the frozen detector evaluation.

Before any new TEST scoring, add a supervised observation model at the same joint-VAL layer. The motivation is to distinguish a newly introduced error from a later step that inherits or repairs one. The model compares the endpoint, within-step pool and change from the mean of earlier predicted error evidence with 128 TRAIN landmarks. Draw landmarks without labels, with equal opportunity for trajectories. Fit two L2-regularized logistic heads on TRAIN, one for new errors at every retained step and one for unresolved history among no-new-error steps with a predecessor. At inference the first retained step has zero inherited-error probability. Mix the two observation probabilities separately into the selected pooled error-state filter with weights 0, 0.25 or 0.5. The original filter always contributes. Select by the same two-task VAL rule against the previously registered alternatives. Use per-trajectory histories of model predictions only. The TRAIN bandwidth and scaling, landmark vectors and logistic coefficients are part of the checkpoint. This arm was proposed after the pooled relation fits in the first three domains and initial token VAL results in Logic and Fact. No new TEST scores were inspected.

Lock this candidate set and selection rule across all five domains before any new TEST evaluation. A domain can enter its one final evaluation when its registered VAL candidates and source identities are complete. Results from earlier-finishing domains cannot be used to revise the remaining candidates. Each TEST comparison uses the strongest publicly accepted baseline available in the pinned reference table.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error-state filter (VAL-selected pooled and token readouts) | 81.11 |  |  | 94.05 |  |
| Best reported baseline | 81.09 | 86.34 | 90.28 | 92.27 | 88.55 |
| Difference (pp) | +0.02 |  |  | +1.78 |  |
| Baseline method | SAPLMA | SAPLMA | HaMI | Streaming | Streaming |

Mean difference across the 2 accepted domains is +0.90 pp.

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error-state filter (VAL-selected pooled and token readouts) | 68.04 |  |  | 92.53 |  |
| Best reported baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Difference (pp) | +0.32 |  |  | +0.88 |  |
| Baseline method | Streaming | Global Mean | Streaming | Streaming | Global Mean |

Mean difference across the 2 accepted domains is +0.60 pp.

## Baseline coverage

The reference is the maximum reported for each task and domain in the frozen Qwen comparison. The following baseline entries had no reported value at that revision.

| Domain | Step entries without a value | Prefix entries without a value |
| --- | --- | --- |
| Math | HaMI | HaMI, ICR Probe |
| Science | HaMI, Streaming | HaMI, Streaming |
| Logic | None | HaMI |
| Multi-hop | HaMI | HaMI |
| Factuality | None | HaMI |

Reference revision uses Git blob `406b7f0c4ec6342906b663bdbeb1bf02c09c34de`. [Frozen baseline table](baseline_reference.json)

Differences use the unrounded archived TEST AUROCs. The source record pins each public file by commit, path and SHA-256. [Exact comparator values and source locations](baseline_exact.json)
