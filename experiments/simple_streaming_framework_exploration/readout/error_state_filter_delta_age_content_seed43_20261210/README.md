# Delta error memory v2 — error age and content

The December 4 challenge asks a Prefix detector to distinguish an unresolved error from a recovered one after both trajectories have already shown an error. This experiment gives the correction and reentry heads separate estimates of the duration and content of their respective states. Step continues to predict a new error from the current step. Whether predicted duration reproduces the diagnostic signal from annotated duration is an empirical question.

| Configuration | Correction head reads | Reentry head reads |
|---|---|---|
| Current-step filter, WD 0.01 (archived control) | Current step | Current step |
| Delta v2, age | Current step and unresolved age | Current step and recovered age |
| Delta v2, content | Current step and unresolved content | Current step and recovered content |
| Delta v2, age + content | Both unresolved readouts | Both recovered readouts |

### Prediction

Each split uses only ordered `retained_original_step_ids`. Each retained position advances the clock by one. Preserve original IDs on outputs and reset all states at each trajectory boundary. The frozen generator represents the original text. The detector uses the parent fixed exponential within-step pool $e_t$. The three raw linear heads use the original, unstandardized $e_t$. Only the key uses TRAIN per-coordinate population statistics:

$$k_t=\operatorname{normalize}\!\left(P\frac{e_t-\mu}{\max(\sigma,10^{-6})}\right),\qquad P\in\mathbb R^{32\times d}.$$

The unresolved state carries mass $p$, mean content $m$ and mean age $a$. The recovered state carries mass $w$, mean content $n$ and mean age $r$. Each mean is conditional on membership in its state. Use the unnormalized means for transport and normalize them only for reading. Denote the normalized previous mean by $\hat m$ or $\hat n$ and define $\phi(k,v)=[v,\,k\odot v,\,|k-v|]$. Set both memory readouts to zero when the corresponding state has zero mass.

$$
\begin{aligned}
q_t &= \sigma(w_q^\top e_t+b_q),\\
\rho_t &= \sigma(w_\rho^\top e_t+b_\rho+h_\rho(a)+u_\rho^\top\phi(k_t,\hat m)),\\
\eta_t &= \sigma(w_\eta^\top e_t+b_\eta+h_\eta(r)+u_\eta^\top\phi(k_t,\hat n)).
\end{aligned}
$$

Each $h$ adds a discrete-time hazard **logit**. We specify five linear interpolation knots at retained-step ages 0, 1, 3, 7 and 15, in $\log(1+\mathrm{age})$ space. The function takes its last value above age 15. The two tables and the two relation vectors start at zero. The projected key starts nonzero. Under identical base-head parameters this reproduces the current-step filter at initialization. The earlier sigmoid-gated Delta arm is a separate archived comparison.

### Simultaneous update

All right-hand sides use the previous state. With $g=\operatorname{sg}(q_t)$, compute five flows:

| Flow | Mass |
|---|---|
| New error | $N=g$ |
| Unresolved stays unresolved | $U=(1-g)p(1-\rho_t)$ |
| Recovered reenters | $E=(1-g)w\eta_t$ |
| Unresolved is corrected | $C=(1-g)p\rho_t$ |
| Recovered stays recovered | $R=(1-g)w(1-\eta_t)$ |

$$
\begin{aligned}
p_t &= N+U+E, & w_t &= C+R,\\
m_t &= (Nk_t+Um+En)/p_t, & n_t &= (Cm+Rn)/w_t,\\
a_t &= U(a+1)/p_t, & r_t &= R(r+1)/w_t.
\end{aligned}
$$

Use zero content and age for empty states. The unresolved content update is equivalently $m_t=m+(N/p_t)(k_t-m)+(E/p_t)(n-m)$. The recovered update is $n_t=n+(C/w_t)(m-n)$. Entering a state resets that state's clock to zero. A returning error carries the old content into a fresh unresolved episode. These are conditional first moments over possible states. Two 32-dimensional means do not preserve a separate identity for every error.

### Training and measurement

| Parameter | Setting |
|---|---|
| Step and Prefix targets | Mean Step BCE plus mean Prefix BCE over all retained positions |
| Optimizer | Adam, base heads LR 0.001 and weight decay 0.01 |
| Memory parameters | Active $P,h,u$ use LR 0.01 and zero weight decay |
| Full model additions | $32d+2\times 5+2\times96$ trainable parameters |
| Trajectory batches | Complete shuffled trajectories until at least 256 retained positions, including overflow and the final batch |
| Selection | Split seed 43, fit seed 42, up to 100 epochs, patience 10; parent VAL ordering by mean Step/Prefix AUROC, then mean AP, then lower marginal BCE |
| Validation and test | Always use predicted states, predicted event probabilities and predicted ages. Frozen TEST once after selection in an authorized experiment |

For this experiment the user explicitly authorized teacher forcing on TRAIN. Score position $t$ using strictly earlier retained observations, then use $(Y_t,C_t)$ to write memory for $t+1$. A new error writes $k_t$ to the unresolved state at age zero. A continuing state retains its content and ages one step. Correction transfers unresolved content to the recovered state; reentry transfers it back. Each transfer starts the destination age at zero. A clean prefix before the first observed error has empty memory. If a first observed positive Prefix has Step zero and no earlier observed source, mark the state unresolved with unknown content and observed age zero. The relation read is zero for unknown content. Training outputs $p_t,w_t$ always follow the predicted probability flows, including through earlier steps; labels only determine subsequent memory reads. At VAL/TEST all state writes and reads use the model's own output. This is a per-experiment exception to the project's standard TRAIN history policy.

**VAL criteria.** Track correction AUROC for previous retained Prefix = 1 and current Step = 0, taking current Prefix = 0 as positive. Also report the consecutive-original-ID subset and the class counts. For Prefix $A_{\rm pre}$ and $A_{\rm post}$, use all positives against negatives with no earlier retained positive Prefix or at least one earlier positive Prefix, respectively. Compare the three ablations against the WD 0.01 current-step filter on the same positions, and separately against Fixed exponential (trajectory batch). The intended gain is higher Prefix $A_{\rm post}$ while preserving $A_{\rm pre}$. The archived sigmoid Delta also provides a direct historical comparison. The targets are not claimed improvements.

**Status.** 2/9 Qwen domain–configuration cells independently verified. [Results](result/RESULTS.md)

### Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **91.84** |  | **89.87** |

### Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **86.36** |  | **90.54** |
