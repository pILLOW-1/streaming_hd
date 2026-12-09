# Adjacent last-token transition heads

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

Test whether adjacent reasoning-step endpoints carry stronger evidence of correction and re-entry than adjacent exponentially pooled steps.

| Configuration | Step input | Transition input | Classifier |
|---|---|---|---|
| Adjacent last-token concat | Fixed step exponential pool | Previous and current retained last token | Independent linear correction and re-entry heads |

| Training parameter | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001, weight decay 0.0001 |
| Batch | Whole shuffled trajectories until at least 256 retained positions |
| Loss | Step BCE + marginal Prefix BCE, Step detached in the filter |
| Epochs / patience | 100 / 10 |
| Split / fit seed | 43 / 42 |

Each split uses ordered retained original step IDs. Read the final token of each half-open reasoning span at end minus one in the frozen layer. Reset the predecessor and both filter states at trajectory start. Independently fit layers 1 through 64 for each domain. Select on joint VAL mean AUROC, mean AP and lower BCE. Run the frozen TEST once per domain and verify saved predictions before reporting.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 85.84 | 91.43 |  | 89.93 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 84.33 | 91.00 |  | 89.45 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 77.90 | 85.78 |  | 90.32 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 77.02 | 85.70 |  | 90.30 |
