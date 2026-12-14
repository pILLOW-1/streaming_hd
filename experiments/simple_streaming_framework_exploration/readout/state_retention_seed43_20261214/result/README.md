# Can the filter preserve a correct state?

Qwen, seed 43, current-step heads, stop-gradient, trajectory batches, WD 0.01. Archived VAL scores only. No fitting, new detector inference or TEST access. Independent model replay waived by user instruction.

![Prior state effect and observed separation](retention.png)

**Three domains reverse the influence of the previous state.** Fact retains it. Multi-hop largely loses it within two steps despite the largest observed separation. A positive average gap on naturally different inputs can mask a negative update on identical inputs.

## Same-path intervention

At a boundary with previous Prefix 1 and current Step 0, split on current Prefix, unresolved U (1) or recovered R (0). Compare two initializations on each identical subsequent path, U with (p, omega) = (1, 0) and R with (0, 1). Only the diagnostic initialization changes. The signed difference D is the predicted Prefix probability starting from U minus that starting from R.

$$
D_0=1,\qquad D_k=\prod_{j=1}^{k}(1-q_{t+j})(1-\rho_{t+j}-\eta_{t+j}).
$$

Both initializations keep total mass one. With the same future heads, subtracting the recursions cancels the additive terms. A negative one-step effect means re-entry is more likely than persistence conditional on no new error. This is a property of the learned update. It does not imply that the archived predictions rank the two groups in reverse.

| Domain | Layer | Overlap | D1 (pp) | D2 (pp) | Negative at +1 (%) | Mean absolute D2 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 48 | 51 | -59.31 | 38.22 | 95.48 | 38.37 |
| Fact | 47 | 37 | 74.89 | 54.24 | 1.35 | 54.25 |
| Science | 47 | 517 | -40.17 | 20.51 | 98.80 | 20.54 |
| Math | 47 | 968 | -45.42 | 28.60 | 99.64 | 28.60 |
| Multi-hop | 48 | 71 | -2.02 | 0.66 | 53.92 | 0.76 |

## Group separation

G compares the average predicted Prefix probability of U and R across different paths. Oracle G initializes each path at its correct boundary state. The last column evaluates the existing frozen correction readout at the boundary. It cannot establish the limit of hidden-state information.

| Domain | Archived G0 | G1 | G2 | Oracle G1 | Oracle G2 | 1 - rho AUROC (%) |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 6.09 | 3.55 | 5.47 | -55.97 | 41.17 | 56.42 |
| Fact | 5.11 | 7.84 | 6.57 | 80.45 | 56.99 | 54.82 |
| Science | 3.01 | 3.24 | 3.37 | -36.04 | 24.73 | 58.44 |
| Math | 3.62 | 4.23 | 4.09 | -40.65 | 33.69 | 57.10 |
| Multi-hop | 14.06 | 13.48 | 12.90 | -0.87 | 3.41 | 59.28 |

All gaps in pp. The primary cohort requires unchanged Prefix and no Step error through +2. With only one stable step required, negative rates in Logic, Science and Math remain 94.67%, 98.74% and 99.60%.

## Scope and checks

- Index by ordered retained original IDs. Match on preceding positive Prefix run length (exact 1-4, then floor log2 bins), cumulative previous positive Prefix count and zero-based retained position (both floor log2). Average within each stratum and weight by the smaller group size. D and negative rates weight both arms equally. Overlap sums these smaller sizes. Repeated and overlapping anchors are dependent.
- Reconstruct eta from saved q, p and rho using previous total mass 1 minus the cumulative product of (1-q). Exclude paths where (1-q) times previous recovered mass falls below 0.001 at any propagated step. Check algebraic reconstruction, input hashes, unique IDs, order, label implication and both archived AUROCs. The reconstructed gate is inferred, not independently observed.
- Cohort 0 reselects at each horizon. Cohorts 2 and 10 hold the eligible paths fixed. See index.json for column order. JSON values are fractions. Long horizons may have little overlap. Future stability is an evaluation restriction only. These descriptive results use a previously selected VAL split. They do not demonstrate a performance gain.
- Rebuild from private pinned archives with python local.py INPUT_DIR RESULT_DIR, then python report.py RESULT_DIR in code/ours/state_retention_seed43_20261214. Each archive is named DOMAIN.npz. The result directory is adjacent to the experiment config under its parent. The three remote domains use eight decimal places.
