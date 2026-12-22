# HaMI token selection before ReProbe
Test whether restricting interactions to high-scoring tokens improves Step discrimination.

| Configuration | Selector | Interaction |
|---|---|---|
| HaMITopK | HaMI scorer, floor(n/10)+1 tokens in original order | historical ReProbe on selected tokens |

| Training parameter | Value |
|---|---|
| Qwen layers | Logic 47, Fact 48, Science 49 |
| Split / training seed | 43 / 42 |
| Batch | 128 random steps, stable length microbatches |
| Fused AdamW | LR 0.0005, WD 0.1 except biases and 1D parameters, clip 1 |
| Schedule | 5 epochs, 5% warmup then linear decay |
| ReProbe | projection 1024 then 512, one layer, 16 heads, mean then MLP |
| Step BCE | correctness weight 3 |
| HaMI auxiliary loss | weight 1, per-class means of 1-m^2 for errors and m^2 for correct steps, absent class omitted |
| Smoothness | 0.0008 times squared adjacent changes for length above 8, divided by half the batch size |

The auxiliary loss uses the original random Step batch. It equals paired HaMI loss for balanced batches. Hard selection transmits no classifier gradients to the selector. Use only ordered retained_original_step_ids across all splits. Frozen generator states follow original text. Keep original IDs. Labels are targets only. Select Step VAL AUROC, AP, lower BCE per domain. One frozen TEST per domain, verify saved scores without inference replay. Prefix out of scope.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
