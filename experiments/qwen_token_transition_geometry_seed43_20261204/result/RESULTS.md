# Qwen token transition geometry: first pass

Raw reasoning-token hidden states at the human-specified pre-existing layers. Step and Prefix transitions are grouped separately. TRAIN and VAL are reported separately; no TEST or model inference was performed.

Science uses the best accepted baseline per task: SAPLMA Step layer 51 and Global Mean Prefix layer 50. The other domains use Streaming selections. Absolute distances from different layers are not directly comparable.

## Plots

- [VAL cosine distance](cosine_distance_val.png), [TRAIN cosine distance](cosine_distance_train.png)
- [VAL relative L2](relative_l2_val.png), [TRAIN relative L2](relative_l2_train.png)
- [VAL log norm ratio](log_norm_ratio_val.png), [TRAIN log norm ratio](log_norm_ratio_train.png)

Each panel shows start/end-aligned token offsets from the Step interval that contains a label transition. The annotation does not identify the exact error token. Every adjacent-token metric is computed once per trajectory/layer, then reused across overlapping windows. Means give each trajectory equal weight within its group. Groups can contain different trajectories; n is the maximum number of contributing trajectories at any offset.

## Descriptive VAL boundary peaks

Maximum mean adjacent-token cosine distance within four tokens of the interval start. The controls are 00 for 01 and 11 for 10; they are unmatched descriptive boundaries. These are not effect-size estimates or significance tests.

| Domain | Task | Direction | Layer | Trajectories (max) | Event peak | Control peak |
|---|---|---|---:|---:|---:|---:|
| Logic | step | 0→1 | 51 | 43 | 0.38103 | 0.40248 |
| Logic | step | 1→0 | 51 | 43 | 0.42642 | 0.42623 |
| Logic | prefix | 0→1 | 37 | 46 | 0.17897 | 0.20514 |
| Logic | prefix | 1→0 | 37 | 34 | 0.17642 | 0.17391 |
| Factuality | step | 0→1 | 51 | 108 | 0.43857 | 0.43788 |
| Factuality | step | 1→0 | 51 | 109 | 0.43846 | 0.43580 |
| Factuality | prefix | 0→1 | 51 | 112 | 0.43052 | 0.44505 |
| Factuality | prefix | 1→0 | 51 | 55 | 0.45623 | 0.42331 |
| Math | step | 0→1 | 51 | 104 | 0.38693 | 0.37916 |
| Math | step | 1→0 | 51 | 104 | 0.40093 | 0.40374 |
| Math | prefix | 0→1 | 1 | 106 | 0.01597 | 0.01658 |
| Math | prefix | 1→0 | 1 | 91 | 0.01597 | 0.01600 |
| Multi-hop | step | 0→1 | 51 | 131 | 0.39955 | 0.41386 |
| Multi-hop | step | 1→0 | 51 | 130 | 0.42692 | 0.39435 |
| Multi-hop | prefix | 0→1 | 64 | 133 | 0.63936 | 0.67459 |
| Multi-hop | prefix | 1→0 | 64 | 46 | 0.63999 | 0.63947 |
| Science | step | 0→1 | 51 | 140 | 0.39246 | 0.39664 |
| Science | step | 1→0 | 51 | 140 | 0.40192 | 0.39320 |
| Science | prefix | 0→1 | 50 | 146 | 0.29371 | 0.29935 |
| Science | prefix | 1→0 | 50 | 121 | 0.29161 | 0.28425 |

## Interpretation

Boundary-local movement also appears at non-transition boundaries. A distance peak alone is therefore not an error-specific marker. Transition directions and layers have different shapes and background levels; these descriptive curves do not establish a universal onset/recovery signature. Geometry that separates U from R, or distinguishes a new error from inherited content, has not been established by this analysis.

This first pass covers adjacent cosine distance, relative L2 and norm change around interval boundaries. It does not include anchor-return geometry, phase-resolved full-Step profiles, matched position/length controls, family-cluster intervals, or trained probes. See the [review](../REVIEW.md) before interpreting differences.
