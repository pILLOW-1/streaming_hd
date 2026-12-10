# Multi-candidate error-state filter

Track the remaining active mass of each proposed error using its source-step features. Test whether matching the current step to its source adds information beyond each source's propensity for repair or reactivation.

For retained step $i$, the Step head predicts $q_i=\sigma(w_q^\top e_i+b_q)$. Its candidate starts with fixed birth mass $m_i=\mathrm{sg}(q_i)$ and active mass $a_{i,i}=m_i$. At a later retained step $t$, each event head $k\in\{\rho,\eta\}$ scores the pair using $w_k^\top e_t+u_k^\top e_i+b_k+\beta_k\cos(e_i,e_t)$ followed by a sigmoid. Repair moves mass out of the active state. Reactivation can return up to the candidate's birth mass.

$$
a_{i,t}=(1-\rho_{i,t})a_{i,t-1}+\eta_{i,t}(m_i-a_{i,t-1}),\qquad
p_t=1-\prod_{i\le t}(1-a_{i,t}).
$$

The noisy-OR combines the candidates under a modeling assumption. A negative Prefix target pushes all active masses down. A positive Prefix target permits one or more active candidates. The observed Step and Prefix labels supervise these two outputs, and individual error identities and repairs are latent. Both treatments use every retained source without thresholding or pruning.

| Configuration | Current-step/source linear logits | Cosine term | Prefix |
|---|---|---|---|
| SourceCosine | Independent repair and reactivation heads | One learnable coefficient per head | Noisy-OR over all candidates |
| SourceOnly | Same | Fixed zero | Same |

| Training parameter | Value |
|---|---|
| Model and domains | Qwen, Logic, Factuality, Science |
| Candidate layers | 1 through 64 independently for each arm and domain |
| Step features | Fixed exponential step pooling |
| History | Only ordered retained original step IDs on every split, labels are targets |
| Batching | Complete shuffled trajectories, at least 256 retained positions or end of epoch |
| Objective | Position mean of Step and Prefix BCE, candidate birth mass detached |
| Optimizer | Adam, lr 0.001, weight decay 0.0001 |
| Seeds | Split 43, training 42 |
| Epochs | At most 100, patience 10 |
| Selection | Joint VAL mean AUROC, then mean AP, then lower mean BCE |
| Evaluation | Frozen selected TEST once per arm and domain; saved-only verification |
| Status | 6/6 independently verified |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SourceCosine |  | 86.81 | 90.31 |  | 90.11 |
| SourceOnly |  | 86.81 | 90.31 |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SourceCosine |  | 76.26 | 85.58 |  | 90.54 |
| SourceOnly |  | 76.14 | 85.58 |  | 90.54 |
