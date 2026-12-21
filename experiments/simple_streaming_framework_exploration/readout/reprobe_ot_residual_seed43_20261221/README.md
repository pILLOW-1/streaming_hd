# ReProbe with an optimal transport residual
Test whether matching contextual token distributions to class prototypes improves Step ranking over the historical masked-mean readout.

|Arm|Change|
|---|---|
|OT|Add gamma times (error cost minus clean cost) to the correctness logit. Negate for the error score.|

|Setting|Value|
|---|---|
|Logic / Fact / Science|47 / 48 / 49|
|Split / fit seed|43 / 42|
|Fused AdamW|0.0005, decay 0.1 except biases and vectors, clip 1|
|Schedule|5 epochs, 5% warmup, linear decay|
|Batch|128 steps, stable length sorting, historical microbatches|
|OT|8 trainable 512-D prototypes per class, standard normal initialization, uniform marginals, squared Euclidean cost, entropy coefficient 32, 20 Sinkhorn iterations, gamma initialized at zero|
|BCE|correct class weight 3, negate logits for error scores|

Ordered retained_original_step_ids only, original frozen text features and IDs. Each step starts fresh. Labels are targets only. Select by Step VAL AUROC, AP, lower BCE. One frozen TEST, replay waived by instruction. No Prefix probe. Weighted logits are ranking scores.
Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
