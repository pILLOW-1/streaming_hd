# Frozen baseline CPU split evaluation

Set `BASELINE_SPLIT_CONFIG` to the private frozen binding JSON. The JSON must provide run output root, canonical split path/SHA, explicit accepted cells and checkpoint SHA, original SAPLMA kernel path/SHA, and each source group with host and original source/readout identity. Public report config documents semantics; input assets are private.

Run `evaluate_train.py gate` inside a legal CPU allocation before admission. Run `evaluate_train.py infer <method.domain>` only on its bound CPU source node, then `verify_saved.py <method.domain>`. The script never trains, reselects, performs VAL/TEST inference or calls a generator. Missing source files stop execution. Preserve bounded outer I/O and all original data/checkpoints.
