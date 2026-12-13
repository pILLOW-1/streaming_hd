# Joint H3 onset contrast

Can Prefix supervision improve the localization of new errors through the historical contrast?

| Configuration | Step | Gradient through onset weights | Gradient through state input q |
|---|---|---|---|
| J1 | Trained | Off | Off |
| J2 | Trained | On | Off |

| Training parameter | Value |
|---|---|
| Model | Frozen Qwen3.8-27B, independent domains |
| Features | Fixed exponential pooling at a common depth per detector |
| Events | Current step, prior mean, H3 contrast with EMA rate 0.25 |
| History | Ordered retained_original_step_ids only across all splits, original generator context and prediction IDs, labels only as targets |
| Seeds | Split 43, training 42 |
| Batch | Shuffled whole trajectories reaching 256 positions |
| Objective | Step and Prefix marginal BCE |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Epochs | At most 100, patience 10 |

All three heads start from scratch. The two extra event projections start at zero. Score before writing each step. The first step supplies context only for subsequent onset contrasts and is scored normally. Project before recurrence using linearity. Select epoch and depth 1 through 64 by joint VAL mean AUROC, mean AP and lower BCE, with lowest depth breaking ties. One frozen TEST per domain and arm. Verify archived IDs, labels, coverage, pair counts and AUROC decomposition. Additional inference waived by user.

Seven initial workers exceeded device memory during loading or preparation. Resume and chain workers keep features in host memory and transfer the active batch. The same CUDA history arithmetic, optimizer and selection protocol apply. The remote driver ran as driver2.py.

Verified domains include Logic, Factuality, Science. See [results](result/RESULTS.md).
