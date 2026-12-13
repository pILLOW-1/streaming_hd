# Within-trajectory token persistence

Test if a shared token direction separates persistent error from recovery within the same reasoning trajectory. Train on current Step-negative positions with an earlier Prefix error. Positives have both preceding and current Prefix positive. Negatives have current Prefix negative. No label enters the online detector.

| Arm | Evidence |
|---|---|
| WD | Frozen domain reference |
| Residual | Fixed slow filter and instantaneous residual |
| Within | Step mean on the trajectory-centered direction |
| Global | Step mean on an unpaired direction |
| Early | First half mean |
| Late | Last half mean |
| Shift | Late minus early |
| Peak | Largest token projection |
| Trough | Smallest token projection |
| Blend | Average Within and Global |
| Joint | Within plus a separate Step ridge score |

| Training parameter | Setting |
|---|---|
| Inputs | Original frozen token states, Logic 48, Fact and Science 47. Ordered retained_original_step_ids only. Odd-length halves share the middle token. |
| Fit | Independent TRAIN ridge per domain on step means. TRAIN z scores divided by sqrt(5120), penalty 10. Within centers by trajectory with equal class mass, weighted by eligible length, using trajectories containing both classes. Global uses centered targets on all eligible steps. |
| Readout | Token scores divided by TRAIN step-score standard deviation. Add 0.45 times evidence to Residual Prefix log odds. Joint adds 0.35 times the Step score to WD Step log odds. Enforce Prefix at least Step. |
| Evaluation | Reused VAL only. No TEST or generator replay. Compare overall and pre/post AUROC against WD. |
| Matched TRAIN trajectories | Logic 58/600 (3,441 eligible positions), Fact 116/609 (1,770), Science 321/652 (75,574) |
| Global TRAIN trajectories | Logic 115 (5,835), Fact 325 (5,658), Science 444 (87,220). The sample sets and weighting differ from Within. |
| Runtime | PyTorch, scikit-learn 1.7.2, CUBLAS_WORKSPACE_CONFIG set to :4096:8. Initial dependency and CUDA failures preceded fitting. Logic and Fact resumed from saved fits after aligning projection dtypes before scoring. |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| Within | 94.423 | 90.108 | 84.354 |  |  |
| Global | 94.423 | 90.108 | 84.354 |  |  |
| Early | 94.423 | 90.108 | 84.354 |  |  |
| Late | 94.423 | 90.108 | 84.354 |  |  |
| Shift | 94.423 | 90.108 | 84.354 |  |  |
| Peak | 94.423 | 90.108 | 84.354 |  |  |
| Trough | 94.423 | 90.108 | 84.354 |  |  |
| Blend | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.656 | 90.231 | 84.772 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| Within | 86.590 | 88.903 | 75.351 |  |  |
| Global | 86.610 | 88.827 | 75.139 |  |  |
| Early | 86.431 | 88.906 | 75.330 |  |  |
| Late | 86.537 | 88.853 | 75.214 |  |  |
| Shift | 86.727 | 88.866 | 74.360 |  |  |
| Peak | 86.623 | 88.759 | 75.231 |  |  |
| Trough | 86.162 | 88.925 | 74.834 |  |  |
| Blend | 86.747 | 88.936 | 75.453 |  |  |
| Joint | 86.684 | 88.849 | 75.344 |  |  |
