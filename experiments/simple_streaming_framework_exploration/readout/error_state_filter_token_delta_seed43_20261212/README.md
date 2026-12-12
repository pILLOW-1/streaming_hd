# Token-level Delta memory on Qwen

Test whether local changes disappear under step pooling. Read the previous memory at every retained token, pool residuals separately for the three events, then write once per step. Original text stays in the frozen generator. Only ordered retained steps enter detector history. Labels are targets only.

| Configuration | Readout |
|---|---|
| Current step WD 0.01 | Archived control |
| Token Delta | Original logits plus three residual readouts from a 32 by 32 matrix |

| Parameter | Value |
|---|---|
| Layers | Logic 48, Fact 47, Science 47 from reference VAL selection |
| Optimizer | Adam 0.001, weight decay 0.01, training seed 42, split seed 43 |
| Objective | Step and Prefix BCE, detach Step in the scalar filter |
| Batch | Whole trajectories targeting 256 positions |
| Memory | Unit keys, linear values, uniform write rate 1 / step length, separate softmax over absolute residual scores |
| Selection | One checkpoint per domain, mean VAL AUROC then AP then negative BCE, patience 10 of 100 epochs |
| Evaluation | Screen VAL first. Frozen TEST at most once, no replay per user waiver |

## Update rule

For every retained token in a step, compute a unit key and a linear value from the original hidden state. All tokens read the same pre-step matrix. Each event scores the absolute residual and pools signed residuals. The residual readouts start at zero. The matrix starts at zero for every trajectory.

$$
k_j=\operatorname{normalize}(W_k h_j), \quad
v_j=W_v h_j, \quad
\delta_j=v_j-M_{t-1}k_j.
$$

$$
z_t^a=w_a^\top e_t+b_a+
u_a^\top\sum_{j\in I_t}\operatorname{softmax}_{j\in I_t}
(s_a^\top |\delta_j|)\delta_j,\qquad a\in\{q,\rho,\eta\}.
$$

$$
M_t=M_{t-1}+|I_t|^{-1}\sum_{j\in I_t}\delta_j k_j^\top.
$$

The implementation composes affine updates within each trajectory. Synthetic tests compare outputs and gradients with a sequential reference. All selected VAL predictions are checked against retained IDs and independently rescored. Prefix history is used only to partition negatives during evaluation.

All three VAL fits completed. The configuration did not pass the multi-domain screen. TEST remains unopened. [Results](result/RESULTS.md)
