# Current step versus past suspected errors

Compare each step to a normalized mixture of previous steps, weighted by estimated error probability and exponential recency. Scale the contrast by the estimated chance of a previous event. The first step receives zero contrast.

| Configuration | Prior | Feature |
|---|---|---|
| C1 | Step | Signed difference |
| C2 | Step | Elementwise product |
| C3 | Step | Absolute difference |
| C4 | Prefix | Elementwise product |

| Setting | Value |
|---|---|
| Qwen | Independent Logic 48, Fact 47 and Science 47 |
| Inputs | TRAIN-standardized retained steps only, in original order, no label inputs. Original IDs verified |
| Fit | Ridge Newton step against five-fold TRAIN out-of-fold residuals. Diagonal penalty equal to mean curvature, clip at 2, multiplier 0.25. Recency constant 12 steps |
| Target | All uses steps with a negative Step target. UR also requires a prior positive Prefix target in training. Same unrestricted evaluation |
| Variants | WD original Step or K1 saved ridge revision. Base conditional probability or prior T2 in Science |
| Protocol | Diagnostic VAL only. No TEST or frozen detector replay |

Status: screening complete. [Validation results](result/RESULTS.md)
