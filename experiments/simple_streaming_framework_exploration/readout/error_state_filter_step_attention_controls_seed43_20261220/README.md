# Within-step attention controls

Does content-dependent token interaction improve new-error ranking beyond independent token transforms and uniform context? Both event heads use the original fixed exponential pooling.

| Configuration | Attention on valid tokens |
|---|---|
| E0 | Learned scaled dot-product |
| E1 | Identity |
| E2 | Uniform |

| Training parameter | Value |
|---|---|
| Fixed Qwen layers | Logic 48, Fact 47, Science 47 |
| Split / training seeds | 43 / 42 |
| Step | 5120 to 512, one 16-head block, FFN 2048, mean, 512-512-1 MLP, dropout 0.1 |
| Events | Independent 5120-1 linear heads on original Exp3 |
| Adam | Step 0.0003, events 0.001, WD 0.01 |
| Loss | Step and Prefix BCE, detached Step in both transitions |
| Batch | Complete trajectories to at least 256 positions, retain remainder |
| Epoch cap / patience | 100 / 10 for both tasks |

Within each domain match initialization, trajectory order and dropout. Q/K parameters are present but inactive for fixed attention. Use ordered retained_original_step_ids before detection, original positions on predictions. Generator context stays frozen. Labels are targets only. Select Step and Prefix epochs separately by VAL AUROC, AP, then lower BCE. Combine saved Step and event logits. Training uses TRAIN and VAL only. A subsequent authorization adds one frozen TEST per arm via evaluate.py (evaluation.json). Report VAL ranking with tied pairs worth half. Independent inference replay waived.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
