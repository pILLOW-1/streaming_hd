# Independent token maps for Qwen
Test whether separate nonlinear token representations improve new-error detection and historical error tracking.

| Configuration | Step | Correction | Re-entry |
|---|---|---|---|
| IndependentMLPMean | MLP-Mean-MLP | own MLP-Mean-MLP | own MLP-Mean-MLP |

| Training parameter | Value |
|---|---|
| Split / fit seeds | 43 / 42 |
| Token map / readout | 5120 to 512 GELU / 512 to 512 GELU to 1 |
| Precision | BF16 token projection and GELU, FP32 reductions and readouts |
| Adam / LR / WD | Adam / 0.001 / 0.01 |
| Batch | whole trajectories until at least 256 positions |
| Objective | unweighted Step + Prefix BCE, detached Step in filter |
| Epochs / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen features follow original text. Preserve IDs and use labels only as targets. Each domain independently selects from layers 1-64 by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Independent replay waived by user.
Status Logic, Factuality, Science verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IndependentMLPMean | 91.9704 | 88.3911 | 86.2064 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IndependentMLPMean | 85.7836 | 88.8036 | 77.6520 |
