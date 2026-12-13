# Restrict state revisions to likely error histories

The full temporal adjustment traded pre-error against post-error ranking. Test whether a strong earlier error prediction can limit this interference.

| Configuration | Correction |
|---|---|
| B | Ridge Step and frozen conditional persistence |
| G1 | Apply saved CF3 proportionally to the largest previous Prefix score |
| G2 | Apply saved CF3 only if an earlier Prefix score reached 0.5 |
| G3 | Fit the old-error residual only on previously positive histories in TRAIN and apply the soft gate |
| G4 | As G3 with a hard gate |
| G5 | Fit the probability of any earlier error as a routing probability using held-out TRAIN predictions, then interpolate G3 and B |
| G6 | Use the same learned routing probability for CF3 |

| Parameter | Setting |
|---|---|
| Data | Three Qwen domains independently. Seed 43. TRAIN out-of-fold predictions and stored VAL scores only. |
| History | Only ordered retained_original_step_ids. Gold labels define TRAIN targets and eligibility only. No labels or final length enter causal features. |
| Correction | Depth 2, 40 logistic boosting rounds, learning rate 0.1 and ridge 10. Interpolate in conditional log odds. |
| Comparison | All VAL changes vs original WD 0.01. Require overall gains and post-error separation. No TEST. |

Status: screening complete. [Validation results](result/RESULTS.md)
