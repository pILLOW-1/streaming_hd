# Previous-state conditioned with token-mean or Step-mean Prefix pooling

## Motivation

Isolate whether exponential recency weighting is needed in the causal Prefix representation. Equal token averaging changes temporal weighting without adding parameters or supervision. This comparison alone cannot establish a causal mechanism or resolve overfitting.

| Configuration | Step representation | Prefix representation | Structure/loss | Status |
|---|---|---|---|---|
| Accepted previous-state control | Fixed exponential coefficient3 within current Step | Fixed exponential coefficient.003 over reasoning Prefix | Own detached previous Prefix gate, cloned g0/g1; three-state CE | Saved accepted Logic/Fact reference |
| UniformTokens | Identical Step representation | Equal token weight over the causal reasoning Prefix | Identical structure and three-state CE | Complete; independently accepted |
| UniformSteps | Identical Step representation | Arithmetic mean of e_i over all original Steps i<=t | Identical structure and three-state CE | Complete; independently accepted |

Let E_t be the current Step endpoint and o the original reasoning start. Set c_t = sum_{j=o}^{E_t-1} h_j / (E_t-o). This is token averaging, not averaging Step vectors. Include all original intervening tokens, exclude prompt tokens and future tokens. Preserve the original frozen BF16 token states and native FP64-accumulator/FP32-output Global Mean implementation. Preserve retained-endpoint rounding using the same native pooling function. Propagate own predicted state through every original Step, including gaps in supervised positions. For UniformSteps set c_t=(e_1+...+e_t)/t, with one equal vote per original Step, irrespective of token length. Include the current Step and any unsupervised intermediate original Steps. Its FP64 accumulator consumes the same native FP32 e_i and emits FP32. No normalization or learnable adapter is added.

q_t = sigmoid(w_S^T e_t + b_S); r_t = sg(pi_{t-1}) sigmoid(a_1^T c_t+b_1) + (1-sg(pi_{t-1})) sigmoid(a_0^T c_t+b_0); pi_t = q_t+(1-q_t)r_t. First gate0, reset per trajectory. Clone the two Prefix branches at initialization, as in the accepted control.

| Training parameter | Setting |
|---|---|
| Model/data | Frozen Qwen; unchanged corrected question-family Random622 seed43 Logic/Fact IDs/labels |
| Layers |64 independent candidates per arm/domain;256 total fits |
| Batch |256 supervised positions; original shuffle, training seed42 |
| Optimizer |Adam lr.001, weight_decay.0001 |
| Budget |max100epochs; patience10 |
| Parameters |15363, unchanged |
| Selection |Joint VAL mean Step/Prefix AUROC, then AP, then lower marginal BCE; global layer selection |
| TEST |Selected frozen model once per domain; saved-prediction metrics and ID/label/coverage acceptance |
| RunPod |Four4090 explicitly approved; maximum measured safe independent layer fits per card, disjoint shared queue, automatic refill |
| Timing |Start after storage migration acceptance; target60minutes, report actual risks |

Current status: all 256 candidates and four once-only frozen TEST evaluations completed and independently accepted. All four cards closed. Completed within the original one-hour target after storage acceptance. Do not reopen Math extraction. Use the verified replacement1000GB volume; no new backbone extraction or private Cetus data transfer. Reuse accepted controls without refitting. Keep full per-layer model/optimizer/RNG/checkpoints independent, return verified artifacts, close cards promptly, and publish independently accepted domains normally. Leave unfinished result cells empty.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Streaming |79.75| |89.22|92.27|88.55|
| Best baseline |79.75|86.34|90.28|92.27|88.55|
| Fixed exponential |79.53|85.35|90.44|93.52|90.19|
| Previous-state conditioned control | | |91.19| |90.36|
| Previous-state conditioned + token-mean Prefix |  |  | 90.64 |  | 90.36 |
| Previous-state conditioned + Step-mean Prefix |  |  | 91.17 |  | 90.36 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Streaming |67.72| |83.96|91.64|88.89|
| Best baseline |67.72|73.98|83.96|91.64|89.05|
| Fixed exponential |61.34|76.35|84.04|90.78|89.00|
| Previous-state conditioned control | | |84.88| |89.77|
| Previous-state conditioned + token-mean Prefix |  |  | 83.04 |  | 89.70 |
| Previous-state conditioned + Step-mean Prefix |  |  | 83.82 |  | 89.38 |

## Interpretation and validation

Neither equal-weight Prefix arm exceeds the saved previous-state conditioned control on these two domains. Step-mean Prefix is higher than token-mean Prefix on Logic, but lower on Fact. This is a two-domain, single-training-seed comparison; it does not identify a mechanism or establish a remedy for overfitting. The Step inputs and direct gradient remain unchanged, but joint VAL layer/epoch selection may change the reported Step result. Controls were reused without retraining.

All candidate VAL metrics and global selection, saved TEST metrics, IDs/labels/coverage, source identities, full Adam/RNG states and pooling identities passed independent CPU checks. Additional model replay was waived by direct human instruction, not marked PASS. Actual compute: two RTX4090 and two RTX PRO4500 Blackwell, total $3.22/hour; identical pinned packages and synthetic numerical/gradient checks passed before device admission.
