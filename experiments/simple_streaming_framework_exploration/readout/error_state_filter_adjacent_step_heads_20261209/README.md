# Error-state filter with adjacent-step event heads

Test whether the previous retained step supplies evidence for correction and re-entry beyond the current step alone. The unit of observation is the frozen within-step exponential pool at the candidate generator layer.

| Configuration | New-error head | Correction and re-entry heads |
|---|---|---|
| Current-step control | Linear sigmoid on the current pool | Independent linear sigmoids on the current pool |
| Adjacent-step heads | Same linear sigmoid on the current pool | Independent linear sigmoids on the concatenation of the previous and current pools |

## Model

On TRAIN, VAL and TEST, first order the trajectory by its retained original step IDs. Write e_t for the fixed step_exp3 pool and use a zero vector before the first retained step. Reset that vector and both filter states at every trajectory boundary. For retained IDs 2 and 5 in succession, the input at 5 is [e_2; e_5]. Keep original IDs on predictions. Step and Prefix labels enter only as targets.

Concatenate the previous and current step pools once along the feature dimension and pass that tensor to both event heads:

```python
event_input = torch.cat((previous_step_pool, current_step_pool), dim=-1)
q = step_head(current_step_pool).sigmoid()
rho = correction_head(event_input).sigmoid()
eta = reentry_head(event_input).sigmoid()
```

Each event head is a separate `nn.Linear(2 * d, 1)`. For Qwen the concatenated feature width is 10,240. In each event head, initialize the first d weight columns to zero and copy the matched control's initial weights into the last d columns, with the same initial bias. This adds 2d trainable scalars across the two heads. Each retained step is pooled once.

Let a_t = stopgrad(q_t) and initialize p_0 = omega_0 = 0. Compute both updates from the previous states:

    p_t     = a_t + (1-a_t) [p_(t-1) (1-rho_t) + omega_(t-1) eta_t]
    omega_t =       (1-a_t) [p_(t-1) rho_t + omega_(t-1) (1-eta_t)]

Gradients propagate through the two states across retained steps. The Step BCE trains the Step head. The Prefix BCE trains the two event heads through the recurrence.

## Training and evaluation

| Parameter | Setting |
|---|---|
| Loss | Step BCE + Prefix BCE with unit weights, averaged over all retained positions in the batch |
| Batching | Complete shuffled trajectories accumulated to at least 256 retained positions; keep overflow and final batch |
| Optimization | Adam, learning rate 0.001, weight decay 0.0001, training seed 42 |
| Candidate selection | Corrected split seed 43, same candidate layers as the matched control; up to 100 epochs, patience 10; maximize joint VAL mean AUROC, then mean AP, then minimize marginal BCE |
| Evaluation | Freeze the selected checkpoint and evaluate TEST once; report Step and Prefix AUROC and Prefix A_post on matched prediction IDs |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 85.84 | 91.43 |  | 89.93 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 77.90 | 85.78 |  | 90.32 |
