# Previous-state conditioning with g1-only recurrent PoE

Motivation: test whether a restricted alarm/state-history bias branch can absorb history predictability in the continuation branch. This is an inductive bias, not a guarantee of pure nuisance information or zero main-head gradients.

## Configuration

| Configuration | Step/g0 | g1 | Bias inputs | Status |
|---|---|---|---|---|
| S + g1-PoE | Unchanged previous-state-conditioned S | Fixed pooled Prefix logit plus detached GRU bias | Detached current q and detached previous predicted Prefix | Logic/Fact accepted |

GRU input2 hidden4, trajectory state0, full BPTT. v/gamma0 restores S initially. Original heads initialized first; both conditional heads clone the same original Prefix head. No adapter or learned pooling. Use all original steps, including unsupervised gaps; use own predicted history during training and inference.

The detector has15363 original S parameters and101 bias-module parameters,15464 in total. Detached feedback is evaluated with a reference-validated fused recurrence; the GRU reads those same detached inputs to obtain full-BPTT gradients. No additional scientific VAL/TEST evaluation is introduced.

Runtime control uses controller_v2.py after a shared-filesystem append-open race stopped one original dispatcher. CONTROL_CONTINUATION.json pins the original and replacement control sources. Original source freeze, scientific worker and reader remain unchanged; existing fit processes were adopted without signals, duplicate fits or checkpoint loss. Original controller.py is retained for provenance.

## Training parameters

| Batch | Optimizer | LR | Weight decay | Seed | Maximum epochs | Patience | Auxiliary coefficient |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | Adam | 0.001 | 0.0001 | 42 | 100 | 10 | 1 |

Original CE3 updates only Step/g0/g1; auxiliary masked BCE updates only GRU/readout, with g1 base logit detached and previous predicted Prefix as detached weight. Both losses use the original batch denominator, not weight-sum normalization. Each of64layers trains independently. Joint VAL meanAUROC/AP/lower marginalBCE selects one frozen TEST per domain. No extra detector replay. Native corrected seed43 labels and original fixed pools are reused.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 |  | 90.36 |
| Simple Streaming (Prefix GRU PoE) |  |  | 90.44 |  | 90.42 |
| Simple Streaming (S + g1-PoE) |  |  | 91.19 |  | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | 84.88 |  | 89.77 |
| Simple Streaming (Prefix GRU PoE) |  |  | 84.05 |  | 88.87 |
| Simple Streaming (S + g1-PoE) |  |  | 84.88 |  | 89.81 |
