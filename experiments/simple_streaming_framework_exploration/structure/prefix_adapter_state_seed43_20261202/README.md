# Prefix adapter with previous-state conditioning

Motivation: combine the Prefix-only adapter representation with separate continuation and re-entry readouts. Keep the original Step path.

## Configuration

| Configuration | Step | Prefix | Previous-state gate | Status |
|---|---|---|---|---|
| Prefix adapter + previous-state conditioned | Original fixed pool | Rank64 adapter, learned Prefix query, two conditional heads | Detached own prediction; all original steps; first0 | Logic/Fact accepted |

The adapter is shared by both Prefix branches: $\tilde h_j=h_j+U\,\mathrm{GELU}(Vh_j)$, with rank64. Prefix pooling uses scores $0.003j+u_P^\top\tilde h_j$. Step reads the unchanged exponent3 pool of original $h_j$.

Let $g_{1,t}=\sigma(a_1^\top\tilde c_t+b_1)$ and $g_{0,t}=\sigma(a_0^\top\tilde c_t+b_0)$. Then $r_t=\mathrm{sg}(\pi_{t-1})g_{1,t}+(1-\mathrm{sg}(\pi_{t-1}))g_{0,t}$ and $\pi_t=q_t+(1-q_t)r_t$, with initial state0. Recompute history using the current model at every position batch. Include all original intermediate steps for state propagation; supervise only the original retained positions. Historical gates are detached.

Both branches clone the original Prefix head. U and the Prefix query start at0; V uses the same random initialization as the Prefix-adapter-only control. Original main heads are initialized first with the same seed. The initial prediction matches Simple within the validated FP32 reference tolerance. Adapter/query gradients originate only from the Prefix branch. No residual readout or auxiliary loss is added.

## Training parameters

| Batch | Optimizer | LR | Weight decay | Seed | Maximum epochs | Patience |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Adam | 0.001 | 0.0001 | 42 | 100 | 10 |

Selection: independent layer fits; joint VAL mean AUROC, AP, lower marginal BCE. Frozen selected TEST once per domain. No auxiliary loss. Original corrected seed43 labels, native token features and original step geometry. No teacher forcing; no gradients through historical state. Controls reuse accepted results, no retraining.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 |  | 90.36 |
| Simple Streaming (Prefix adapter only) |  |  | 90.98 |  | 90.07 |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 91.00 |  | 89.84 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | 84.88 |  | 89.77 |
| Simple Streaming (Prefix adapter only) |  |  | 84.99 |  | 87.83 |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 81.46 |  | 88.55 |
