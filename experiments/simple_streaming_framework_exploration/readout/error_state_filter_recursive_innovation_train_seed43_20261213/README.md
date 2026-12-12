# Recursive prediction errors | Qwen TRAIN screen

Question-specific content can overshadow changes in the claim being evaluated. Predict the current representation from prior retained steps by recursive ridge regression and pass the innovation to a single detector. Original generator text stays frozen. Use only ordered retained_original_step_ids, with labels as targets.

| Configuration | Extra input |
|---|---|
| Base | None |
| Innovation | Residual after projecting on the previous steps with ridge regularization |
| Surprise | Elementwise residual magnitude minus magnitude before projection |

| Parameter | Value |
|---|---|
| Split | TRAIN only. Question families shuffled with seed 4313 into 60% fit, 20% selection and 20% audit. No VAL or TEST |
| Depth | Prior WD depth, 48 for Logic, 47 for Factuality and Science |
| Features | Fit-only z-scores clipped to 4. Fit-only median coordinate scale. Ridge 0.25 on Gram matrix divided by feature width |
| Training | Seed 42, Adam 0.001, WD 0.01, 20 epochs, shuffled trajectories to 256 steps, matched initialization |
| Selection | Sum of Step and Prefix AUROC. Score once on audit families. These are new partitions of previously used training data |

Three TRAIN audit screens verified. [Results](result/RESULTS.md).
