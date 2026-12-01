# Prefix-only PoE with an alarm-history GRU

Replace only the previous-Prefix linear bias model with a GRU over detached Step alarm probabilities. This tests a restricted alarm-history prior without direct access to token or pooled representations. q still carries compressed content-related information; this is not proof of a pure nuisance channel.

| Configuration | Step | Prefix bias model | Loss | Status |
|---|---|---|---|---|
| Simple Streaming (Prefix GRU PoE) | Original fixed exponential head | GRU input1 hidden4 over q1..qt; s0zero; detached q and detached bias in main forward | Original CE3 + masked Prefix bias BCE, full-batch mean | Logic/Fact independently accepted |

| Training parameter | Value |
|---|---|
| Domains / labels | Qwen Logic/Fact; unchanged corrected seed43 |
| Candidates | 64 independent layers/domain |
| Batch / optimizer | 256 positions; Adam lr.001 wd.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Initialization | Original heads first, GRU random, v/gamma zero |
| Parameters | Original10242 + GRU84 + readout5 =10331 |
| Recurrence | All original steps through current; full GRU BPTT; q detached |
| Selection | Joint VAL mean AUROC, AP, lower marginal BCE |
| TEST | Selected frozen model once/domain, no extra replay |

No adapter, learnable pooling, auxiliary Step loss or true history-label input. Training and inference use the same detached model alarm sequence. Retained-label gaps do not remove alarms from the recurrent history. Bias participates at inference.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (Prefix GRU PoE) |  |  | 90.44 |  | 90.42 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (Prefix GRU PoE) |  |  | 84.05 |  | 88.87 |

Logic/Fact: 128 independent candidates and two frozen TEST evaluations passed saved-prediction CPU acceptance. Other domains were not requested for this run. No new reference training, extra model replay, mechanism claim or motivation-document adoption.
