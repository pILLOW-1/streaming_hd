# Qwen Science layer 47, VAL diagnostics (%)

Each fit used 4,300 training anchors. Global correction AUROC compares 2,897 corrections to 16,152 continuations. Within-episode accuracy covers 1,253 corrections with an earlier eligible continuation. Average win rates over all 12,022 pairs within episodes first, then equally across episodes. Ties count half. Epochs were selected on this same within-episode metric. No TEST.

| Probe | Epoch | Global AUROC | Within episode | Real rise | Control rise | Gap (pp) | Matched level | Matched change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WD | fixed | 57.85 | 54.22 | 54.93 | 50.14 | 4.79 | 56.70 | 52.88 |
| D1 | 8 | 58.12 | 53.91 | 54.31 | 51.12 | 3.19 | 55.98 | 51.18 |
| D2 | 2 | 53.54 | 55.17 | 53.08 | 50.15 | 2.93 | 56.50 | 51.81 |
| D3 | 1 | 55.36 | 57.29 | 55.44 | 48.17 | 7.27 | 54.21 | 54.19 |

Matched comparisons cover 974 corrections in 92 trajectories with 6,442 matched pairs. For each correction and its last eligible earlier continuation, use other trajectories still unresolved at the same age and lag, with the same log2 bins for retained position plus one and both token lengths. Each correction receives equal weight. A control can recover later.

Real and control rise measure the fraction of later scores above their respective earlier scores. Matched level ranks the correction above its control. Matched change compares score differences over the same lag. WD uses probabilities, trained probes use logits. Rankings of changes can depend on the score scale. These diagnostics do not evaluate a new Prefix detector.
