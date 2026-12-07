# HaMI on cumulative Prefix bags

This extension tests the original HaMI scorer on all reasoning tokens visible through the current Step, instead of only the current Step. The scorer, MIL loss and original training recipe remain unchanged. Each generator/domain has an independent fit and its own Prefix labels. This experiment is separate from the original 135-cell baseline matrix and from the cancelled Simple Streaming experiments.

| Configuration | Token bag | Layers |
|---|---|---|
| HaMI Prefix, ori | reasoning start through current Step end; no prompt-only or final-Answer-only tokens | DS-L8:32; Gemma-4-31B:60; Qwen:64 |

| Training parameter | Value |
|---|---|
| Data partition / training RNG | corrected model-specific seed43 / seed42 |
| Scorer | native width →256→scalar; BN, ReLU, dropout0.3, sigmoid |
| MIL aggregation | original top floor(0.1n)+1 token scores |
| Sampling / budget | original balanced cycles;128 normal +128 abnormal;100 updates |
| Optimizer | Adam lr0.001, weight decay0.0005 |
| Scheduler | ReduceLROnPlateau factor0.1, patience20, min lr1e-6 |
| Selection | complete own VAL AUROC, then AP, then lower BCE; unique winner |
| Threshold / TEST | own VAL F1max, then one frozen selected TEST |

The official ori loss, ranking and smoothness terms retain their original settings. Tokens preserve their original causal context and BF16 source identities before conversion to detector inputs. Model, optimizer, BN, sampling-cycle and RNG states remain independent across layers.

[Results](result/RESULTS.md) and the [result index](result/index.json) contain only independently accepted saved-prediction results. Unfinished configurations stay blank. Source acceptance, prediction, assignment and scientific-contract hashes are retained in each JSON; arrays, sample text, features, weights and machine paths are excluded. See [configuration](config.json) and the existing [HaMI implementation provenance](../../code/baselines/hami/README.md).

## Explicit single-layer training exception

Gemma Factuality Prefix layer1 was restarted once under direct human approval after19 updates from an attempt that lacked complete continuation state. The replacement retained the original100-update recipe; the prior attempt remains archived. Other candidates retain their original complete-state continuation budgets, and selected TEST was not replayed. The immutable approval hash is retained in the Factuality result JSON.
