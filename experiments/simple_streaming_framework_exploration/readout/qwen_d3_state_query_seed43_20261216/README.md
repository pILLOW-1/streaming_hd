# D3 | Active state observation
Does a fixed question expose unresolved errors more clearly than the original endpoint?

| Arm | Input | Readout |
|---|---|---|
| D3 | Original native prefix followed by a fixed question | Last query token |
| Paired control | Same forward pass | Last original step token |

| Parameter | Value |
|---|---|
| Qwen3.8-27B frozen, BF16 | Science 47, Logic 48, Factuality 47 |
| Probe | Separate L2 logistic regression per domain and readout, C=1, unit-length representations |
| Seed | 43, at most three randomly ordered eligible positions per trajectory |
| History | Original generator text. Only retained_original_step_ids in order define detector history. Labels only for diagnostic groups and targets. |
| Protocol | Earlier retained Prefix positive, current Step zero. Predict current Prefix. Train only on TRAIN. Report pooled and mean within-trajectory VAL AUROC for mixed trajectories. No layer search, no generation, no TEST. |

Query after two newlines: Does the reasoning so far still rely on any incorrect intermediate conclusion that has not been corrected?

Status: [Completed on sampled TRAIN/VAL](result/RESULTS.md). Diagnostic only.

[Probe implementation](code/probe.py) expects the pinned Qwen checkpoint (revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0), tokenizer, a ready marker and a private data.gz in the working directory. Each record contains domain, split, trajectory ID, native token IDs and selected positions. Each position contains original step ID, exclusive token end, Prefix target, retained index, length and count of earlier positive Prefix labels. Shuffle eligible positions per trajectory with Python random.Random(str(sample_id) + "_43") and keep up to three. Only the token end and token IDs determine the model input.
