# Frozen-model TRAIN AUROC: Cetus Math and Multi-hop

These are in-sample TRAIN metrics for the already frozen own-VAL-selected fixed-exponential trajectory-batch models. The supplement adds no training updates, layer selection, threshold selection, VAL inference or TEST inference. The original accepted TEST results remain unchanged.

The original raw unnormalized FP32 Step exponential3 / Prefix exponential0.003 pools and original10242-parameter linear ordered heads were evaluated on CPU, in4096-position inference batches. TRAIN IDs and labels follow the canonical seed43 order. Every TRAIN prediction was saved privately and independently checked for complete coverage, checkpoint identity, finite ordered probabilities and AUROC using both rank sums and sklearn with float64 metric accumulation. All original features and checkpoints are retained.

|Domain|Frozen layer/epoch|TRAIN positions|Step TRAIN AUROC (%)|Prefix TRAIN AUROC (%)|
|---|---:|---:|---:|---:|
|Math|L35e3|300980|83.146844|79.408951|
|Multi-hop|L47e6|29936|96.208112|93.877288|

TRAIN values describe the frozen model on its fitting split and are not held-out performance estimates. Checkpoint, split, source-receipt and saved-prediction identities are recorded in the domain JSON files.
