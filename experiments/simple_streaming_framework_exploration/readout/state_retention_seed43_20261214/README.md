# Qwen state retention
Do WD 0.01 predictions retain a boundary correction through later stable steps?

| Diagnostic | Initialization |
|---|---|
| Archived | Saved VAL probabilities |
| Oracle | Correct state at boundary |
| Opposite | Opposite state at boundary |
| Current | Frozen linear correction head, scored as 1 minus rho |

| Parameter | Value |
|---|---|
| Split | Reused VAL, seed 43. No TEST or new fit |
| Layers | WD-selected layer per domain |
| History | Ordered retained original step IDs |
| Match | Prior active duration, earlier positive count, position |
| Horizons | 0 to 32 retained steps |

Complete on all five domains. [Results and limitations](result/README.md). Labels only define evaluation groups and diagnostic initial conditions.
