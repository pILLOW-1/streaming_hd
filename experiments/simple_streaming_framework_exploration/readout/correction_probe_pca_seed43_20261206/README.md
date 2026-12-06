# PCA correction-state probes at nine fixed layers

Test whether reducing feature dimensionality improves the TRAIN/VAL generalization gap seen in raw5120D correction-state probes. No layer search and no TEST.

| Configuration | PCA dimension | Fit split | Whitening |
|---|---:|---|---|
| PCA32 |32|TRAIN only|None|
| PCA128 |128|TRAIN only|None|
| PCA512 |512|TRAIN only|None|

Fixed layers: Logic endpoint1/e51/c1; Fact endpoint4/e36/c39; Science endpoint8/e28/c29. The three dimensions use nested columns of the same TRAIN-only randomized PCA per readout. Labels do not fit PCA. VAL is transformed using the frozen TRAIN mean and basis. Mean subtraction is part of PCA; no per-dimension standardization, unit-norm scaling or whitening is applied.

| Training parameter | Value |
|---|---|
| Eligibility/target | Previous adjacent original Prefix1, current Step0; currentPrefix0 positive |
| Features | Frozen original5120D TRAIN/VAL only |
| PCA | Seed42, q544,4power iterations; retain512 then nested32/128 |
| Probe | Zero linear+bias, BCE + weight squared/(2N), unpenalized bias |
| Optimizer | Native LBFGS lr1/history100/strong_wolfe, max1000/max_eval1250 |
| Stopping | Original grad1e-7/change1e-9 retained |
| Recording | Initial and every accepted update: TRAIN BCE/objective and VAL AUROC |
| Selection/evaluation | Final and trajectory-best VAL descriptive; no TEST or extra layer selection |
| Comparator | Previous accepted raw5120D fixed-layer TRAIN/VAL curves; no raw refit |
| Resources | One cheapest sufficient GPU <=0.28USD/hour, hard1hour, immediate close |

Status: COMPLETE, all27 probes independently accepted; GPU deleted in11.51minutes. [Results](result/RESULTS.md). Original feature volume and producing-node sources retained. Only code/configuration/numeric curves/plots may be published; private projection matrices, samples and weights remain private.
