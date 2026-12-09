# Adjacent-step event heads with RSP MLPs

Compare the independent linear concat event heads with two independent RSP-style MLPs on the identical concatenation. The Step head reads only the current retained step. At each trajectory start the predecessor is zero.

| Configuration | Step | Correction and re-entry |
|---|---|---|
| RSP MLP concat | Linear(d,1) | Each head: input dropout 0.1, Linear(2d,d), GELU, hidden dropout 0.1, Linear(d,1), sigmoid |

| Training parameter | Setting |
|---|---|
| Model and data | Qwen, Logic/Fact/Science, corrected split seed 43; retained steps only for detector history |
| Training | Adam lr 0.001, weight decay 0.0001, seed 42, at least 256 retained positions in complete shuffled trajectories |
| Selection | 64 independent layers per domain, 100 epochs, patience 10, joint VAL AUROC, AP, then lower marginal BCE |
| Loss and evaluation | Step/Prefix marginal BCE, detached Step in both state transitions, single frozen TEST after all 64 VAL candidates |

**Status** 1 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (adjacent retained-step concat, RSP MLP; stop-gradient; trajectory batch) |  |  |  |  | 89.35 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (adjacent retained-step concat, RSP MLP; stop-gradient; trajectory batch) |  |  |  |  | 89.79 |
