# Qwen WD joint ranking errors on VAL

Measure how much Step and Prefix AUROC loss comes from the same inverted pairs before fitting a joint loss.

| Configuration | Input | Comparison |
|---|---|---|
| WD 0.01 | Frozen seed43 VAL predictions | All 11 vs 00 pairs, including across trajectories |

| Training parameter | Setting |
|---|---|
| New fits | None |
| Original detector | Three sigmoid heads, stopped Step gradient, trajectory batches |
| History | Ordered retained_original_step_ids only, original IDs preserved. Labels only group evaluation rows. |

Original joint VAL selection retained. No TEST access or model replay. Shared inversions require strictly lower scores for the 11 position on both tasks. Task losses charge half for ties. Each contribution uses the full task pair denominator. This is descriptive accounting, not an attainable gain.

Status: verified on five domains. Independent replay waived by user instruction.

## Step VAL

| WD 0.01 | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| AUROC (%) | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Both inverted (pp) | 2.476 | 1.936 | 2.868 | 2.670 | 0.381 |
| Share of all losses (%) | 44.398 | 19.575 | 18.333 | 13.829 | 5.828 |
| All 11 vs 00 losses (pp) | 4.380 | 4.131 | 7.033 | 7.454 | 2.077 |
| Remaining losses (pp) | 1.197 | 5.761 | 8.613 | 11.855 | 4.453 |

## Prefix VAL

| WD 0.01 | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| AUROC (%) | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Both inverted (pp) | 0.250 | 0.629 | 0.452 | 0.480 | 0.092 |
| Share of all losses (%) | 1.882 | 5.674 | 1.743 | 1.529 | 1.226 |
| All 11 vs 00 losses (pp) | 1.052 | 2.285 | 2.351 | 1.827 | 0.796 |
| Remaining losses (pp) | 12.246 | 8.806 | 23.600 | 29.582 | 6.686 |
