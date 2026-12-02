# Simple Streaming: previous-state-conditioned Prefix head

Status: COMPLETE current five-domain scope. All five domains each completed64 candidates, one frozen selected TEST and independent saved-prediction CPU acceptance. Science is independently accepted. Original RunPod Logic/Factuality results and provenance are retained without refitting.

## Motivation

Simple Streaming uses one conditional Prefix head for both continuing an erroneous state and entering an erroneous state after a clean state. These transitions may require different decision boundaries even when both read the same causal Prefix representation. Test this hypothesis by conditioning that head on the detector's own previous Prefix probability. Improvement is a hypothesis, not an established mechanism.

Change only the definition of r_t. Keep the Step representation e_t, Prefix representation c_t, Step head, three-state probability construction and loss unchanged. This introduces scalar state feedback; it does not add a historical representation bank or error-memory vector.

## Configurations

| Configuration | Step / Prefix inputs | Conditional Prefix head | Feedback | Loss |
|---|---|---|---|---|
| Simple Streaming (fixed exponential), control | Original raw fixed exponential e_t / c_t | One linear sigmoid | None | Original three-state CE |
| Simple Streaming (previous-state conditioned), proposed | Identical e_t / c_t | Two linear sigmoids, probability mixture | Previous predicted Prefix probability; stop-gradient | Identical three-state CE |

External Streaming and Best baseline rows are reporting references. The matched scientific control is Simple Streaming (fixed exponential).

## Definition

Let Y_t indicate a newly introduced Step error and C_t indicate the current erroneous Prefix state. Valid states are N=(1,1), U=(0,1), R=(0,0).

\[
q_t=\sigma(w_S^\top e_t+b_S),
\]
\[
g_{1,t}=\sigma(a_1^\top c_t+b_1),\qquad
g_{0,t}=\sigma(a_0^\top c_t+b_0),
\]
\[
r_t=\bar\pi_{t-1}g_{1,t}+(1-\bar\pi_{t-1})g_{0,t},
\]
\[
p_{N,t}=q_t,\quad p_{U,t}=(1-q_t)r_t,\quad
p_{R,t}=(1-q_t)(1-r_t),
\]
\[
\pi_t=q_t+(1-q_t)r_t,\qquad
\bar\pi_{t-1}=\operatorname{stopgrad}(\pi_{t-1}),\qquad \pi_0=0.
\]

The first step uses gate value zero, so r_1=g_{0,1}; its r value is not forced to zero. Reset the gate to zero at every trajectory boundary, including split boundaries. The final scores remain Step=q_t and Prefix=pi_t. Neither r_t nor either branch alone is the final Prefix score.

Both branches read the same c_t. Branch 1 represents persistence when the previous Prefix is predicted erroneous; branch 0 represents recurrence/onset when the previous Prefix is predicted clean. These are soft probabilistic roles, not labels establishing what actually happened. Because r_t is conditional on Y_t=0, branch 0 may also capture latent/inherited error missed at the previous step. It must not be interpreted as a second new-Step-error head.

The mixture is in probability space, not logit space. It remains in [0,1], and the three probabilities are nonnegative and sum to one. For target z_t in {N,U,R}, retain L_t=-log p_{z_t,t} with the same numerical implementation and supervised-position reduction as the control. No extra branch supervision, transition loss or auxiliary objective is introduced.

## Causal training and inference

At TRAIN, VAL and TEST, compute the previous pi from the model's own causal rollout on that trajectory. Never substitute C_{t-1}, Y_{t-1}, a true historical label or a thresholded prediction into the gate. This avoids teacher forcing and preserves the same prediction-based state rule across splits; it does not guarantee identical TRAIN and TEST distributions.

Stop-gradient applies only to the previous pi used as a gate. Gradients from the current loss still reach the current Step head and both current Prefix branches, weighted by the gate. There is no backpropagation through earlier steps. Inference still has temporal feedback despite this gradient truncation.

Traverse all original reasoning steps in order to update pi, including steps excluded from the supervised loss when their representations are available. Keep the original loss mask and legal-position rules. Do not treat a masked position or a shuffled mini-batch boundary as a new trajectory. Missing required preceding representations are an input-readiness failure, not permission to reset state.

Preserve the original shuffled batches of 256 supervised positions and loss weighting. For an exact reference implementation, reconstruct each queried position's causal preceding predictions using the current parameter snapshot with no gradient, then evaluate its current-step loss with gradient. Within a mini-batch, all gates must correspond to the parameters before that optimizer update. Epoch-stale cached gates, gold gates and whole-trajectory batches with different update weighting are not silently interchangeable implementations. The implementation recomputes current-model probabilities over all original steps before each optimizer update, then uses a sequential GPU trajectory scan with detached outputs. A synthetic independent sequential reference must match bitwise before training.

## Training parameters and matched control

| Parameter | Control and proposed setting |
|---|---|
| Model / data | Frozen Qwen3.8-27B; corrected whole-question-family random 6:2:2 seed43 |
| Canonical split SHA256 | eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2 |
| Backbone revision | 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 |
| Readouts | Identical original raw fixed exponential Step and causal Prefix pools; BF16 native hidden states, FP32 readouts and detector |
| Step pooling | Normalized exp(3 * linspace(0,1,n)) over the original Step token span |
| Prefix pooling | Normalized exp(0.003 * j), causal from reasoning origin through the current endpoint; original pooling implementation authoritative |
| Width / parameters | Width5120; control10242, proposed15363 trainable scalars; increase5121 from one extra Prefix head |
| Initialization | Seed42; identical initialized Step head; copy the control's initialized Prefix weight/bias into BOTH proposed branches; fresh Adam state per candidate |
| Optimizer | Adam, learning rate0.001, weight decay0.0001, no scheduler |
| Batch / budget | Original shuffled256 supervised positions; max100 epochs, patience10; identical loss masks and reduction |
| Candidates | Same native layers1-64, independent states per domain; authorized five-domain extension; All five domains independently accepted |
| Candidate selection | Joint mean Step/Prefix VAL AUROC; tie-break mean AP, then lower mean marginal BCE |
| Thresholds | Each output's own VAL F1 threshold |
| TEST | Selected frozen joint model once per authorized domain; further diagnostics from saved predictions |

Identical branch initialization makes the initial r_t equal to the control's head for every gate, providing a numerical starting-point check. The branches are untied during training. Their gradient scaling, additional parameter count and Adam state then differ; this two-arm comparison tests the proposed design as a whole and cannot isolate the benefit of state conditioning from added capacity. A capacity-only or shuffled-gate arm would be a separate, subsequently motivated experiment.

Use already accepted control results only when the complete protocol and inputs match; do not refit or replay TEST just to populate a comparison. Joint epoch/layer selection may change Step metrics even though its head and loss construction are unchanged. Such a difference alone is not evidence of improved Step representations.

## Evaluation and acceptance

Report overall Step/Prefix AUROC and AP, VAL-selected thresholds and selected layer/epoch. From saved predictions, also report the existing fixed-complete-positive-pool A_pre/A_post, Step A(N,U)/A(N,R), Prefix A(N,R)/A(U,R), group sizes and mixture weights under their established history rules. Preserve original groups; do not replace true-label analysis groups with predicted gate groups.

Before an authorized run: check zero initial gate and trajectory resets; own-prediction TRAIN/VAL/TEST rollout; stop-gradient; exact initialization equivalence; probability normalization; source/split/position coverage; deterministic mini-batch rollout semantics. Acceptance uses saved prediction IDs/labels/coverage/hashes, candidate VAL selection and final TEST metrics without an additional model replay. No observed gain or mechanism claim is recorded before results exist.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 | 85.35 | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) | **79.85** | 85.35 | **91.19** | **93.52** | **90.36** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | 73.98 | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 | **76.35** | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) | 61.61 | 75.82 | **84.88** | 90.49 | **89.77** |


Control/reference numbers are copied from the existing [fixed-exponential record](../../fixed_exponential_seed43_20261130/README.md) and [baseline snapshot](../../references/baselines_seed43.json). Best baseline is a per-domain/task descriptive maximum, including Streaming. Empty cells mean no independently accepted result here. All five domains are independently accepted; exact metrics and provenance are in [result/](result/RESULTS.md). No unified motivation document is changed.

## Observed results and limits

Logic selects layer47 epoch3; Fact selects layer47 epoch4. Relative to the matched accepted Simple control, Step/Prefix AUROC changes are +0.75/+0.84pp for Logic and +0.17/+0.77pp for Fact. These are single-seed point estimates. In particular, the Step head and its training construction are unchanged, while joint VAL epoch/layer selection changes; Step gains do not identify a direct Step-learning mechanism. Added conditional-head capacity is not separately controlled. No unified motivation document was changed.

All128 candidate checkpoints and saved VAL predictions, selection/thresholds and final TEST predictions were independently checked locally, without detector/backbone replay. The initial input slice compatibility failure occurred before any training update and is preserved in private logs. Experiment follow-up and teardown remained in this chat; accepted results are synchronized normally.

## Cetus continuation

Multi-hop selected layer47 epoch2 after64 independent candidates and one frozen TEST. Step/Prefix AUROC are93.52210124339058%/90.48988987483162%. Saved-prediction CPU checks verified every candidate VAL AUROC/AP/BCE, joint selection, thresholds, checkpoint and prediction hashes, IDs/labels/coverage and all TEST metrics. The initial missing report-directory failure occurred before any fit; the repaired owner ran unchanged model/data/optimizer semantics. Math is independently accepted; Science is independently accepted. [Numeric provenance](result/Multi-hop.json).

## Math completion

All64 independent candidates and the single frozen TEST are independently CPU accepted. Own joint VAL selected layer33 epoch2. Step/Prefix TEST AUROC are79.85430098538792%/61.61288153963295%. The54 previously completed candidates were retained; only10 missing-layer inputs were recovered with exact native controls. Selected TEST used verified source copies. Full metrics, thresholds, checkpoint/prediction hashes and actual source identities are in[result/Math.json](result/Math.json). No additional VAL/TEST inference or original A2 run was performed.

## Science completion and source-control limit

All64 candidates and one frozen selected TEST passed independent saved-prediction CPU acceptance. Joint VAL selected layer34 epoch2; TEST Step/Prefix AUROC are85.35473354345989%/75.81587605432596%. Full metrics, frozen VAL thresholds and checkpoint/prediction/source hashes are in [result/Science.json](result/Science.json). The directly approved substitute-control procedure verifies the same frozen generator against the original Math full-input64-layer BF16 reference plus Science own hidden-state/API and causal checks; fullScience bytes/shapes/current43 identity and coverage passed independent CPU verification. Historical Science BF16 bitwise equality is not established. No additional VAL or TEST inference, accepted-candidate retraining or original A2 execution was performed.
