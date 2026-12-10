"""Freeze one validation-selected layer, score TEST once, then audit saved predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from train import HERE, PARENT, SPLIT_SHA
from val_diagnostics import validation_diagnostics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rank(stats):
    return stats["mean_AUROC"], stats["mean_AP"], -stats["mean_BCE"]


def split_arrays(rows):
    ids, y, c, previous = [], [], [], []
    for row in rows:
        order = row["retained_original_step_ids"]
        steps, prefixes = row["step_hallucination"], row["prefix_hallucination"]
        require(len(order) == len(steps) == len(prefixes) and len(order) > 0, "Incomplete split record")
        require(all(a < b for a, b in zip(order, order[1:])), "Unordered retained IDs")
        seen = False
        for original_id, step, prefix in zip(order, steps, prefixes):
            require(step in (0, 1) and prefix in (0, 1) and step <= prefix, "Invalid targets")
            ids.append(f"{row['sample_id']}:{original_id}")
            y.append(step)
            c.append(prefix)
            previous.append(seen)
            seen = seen or bool(prefix)
    require(len(ids) == len(set(ids)) and len(ids) > 0, "Empty split or duplicate IDs")
    return np.asarray(ids), np.asarray(y), np.asarray(c), np.asarray(previous)


def check_archive(data, reference):
    ids, y, c, _ = reference
    require(np.array_equal(data["position_id"], ids), "Position ID or coverage mismatch")
    require(np.array_equal(data["y"], y) and np.array_equal(data["c"], c), "Label mismatch")
    prob = data["probability"].astype(np.float64)
    require(prob.shape == (len(y), 3) and np.isfinite(prob).all(), "Invalid three-state probability shape")
    require((prob >= -1e-7).all() and (prob <= 1 + 1e-7).all()
            and np.allclose(prob.sum(1), 1.0, atol=2e-6, rtol=0), "Invalid probability mass")
    return prob[:, 0], prob[:, :2].sum(1)


def classification(y, score):
    return dict(AUROC=float(roc_auc_score(y, score)),
                AP=float(average_precision_score(y, score)),
                BCE=float(log_loss(y, np.clip(score, 1e-15, 1-1e-15), labels=[0, 1])))


def decomposition(y, scores, previous, overall):
    positive = y == 1
    negative = ~positive
    pre, post = negative & ~previous, negative & previous
    def stratified(neg):
        eligible = positive | neg
        return float(roc_auc_score(y[eligible], scores[eligible])) if neg.any() and positive.any() else None
    a, b = stratified(pre), stratified(post)
    w = float(post.sum() / negative.sum())
    if a is not None and b is not None:
        require(abs((1-w)*a + w*b - overall) < 1e-9, "TEST AUROC decomposition mismatch")
    return dict(A_pre=a, A_post=b, r=w, n_positive=int(positive.sum()),
                n_negative_pre=int(pre.sum()), n_negative_post=int(post.sum()))


def check_candidates(out, domain, variant, val_rows):
    reference = split_arrays(val_rows)
    _, y, c, _ = reference
    candidates = []
    for layer in range(1, 65):
        leaf = out / f"layer_{layer:02d}"
        record = read(leaf / "DONE.json")
        require((record["domain"], record["variant"], record["layer"], record["split"]) ==
                (domain, variant, layer, "VAL"), "Candidate identity mismatch")
        require(digest(leaf / "best.pt") == record["checkpoint_sha256"] and
                digest(leaf / "val.npz") == record["val_prediction_sha256"], "Changed saved candidate")
        best = record["best"]
        require(1 <= best["epoch"] <= record["epochs"] <= 100, "Invalid selected epoch")
        with np.load(leaf / "val.npz", allow_pickle=False) as data:
            q, p = check_archive(data, reference)
            step, prefix = classification(y, q), classification(c, p)
            actual = {"mean_"+k: (step[k]+prefix[k])/2 for k in ("AUROC", "AP", "BCE")}
            actual.update(step_AUROC=step["AUROC"], prefix_AUROC=prefix["AUROC"])
            require(all(abs(actual[k] - best["metrics"][k]) < 1e-9 for k in actual),
                    "Saved VAL metrics disagree with selected epoch")
            events = data["events"]
            require(events.shape[0] == len(y) and events.ndim == 2 and events.shape[1] >= 4 and
                    np.allclose(events[:, 0], q, atol=2e-6, rtol=0) and
                    np.allclose(events[:, 1], p, atol=2e-6, rtol=0), "Saved VAL events disagree with marginals")
            require(validation_diagnostics(val_rows, y, c, *events[:, :3].T) == best["diagnostics"],
                    "Saved correction or stratified VAL diagnostics disagree")
        candidates.append(dict(domain=domain, variant=variant, layer=layer, epoch=best["epoch"],
                               metrics=best["metrics"], diagnostics=best["diagnostics"],
                               checkpoint_sha256=record["checkpoint_sha256"],
                               val_prediction_sha256=record["val_prediction_sha256"]))
    return max(candidates, key=lambda item: rank(item["metrics"]))


def finalize(root, domain, variant):
    import fcntl
    import torch
    from state_model import StateModel
    sys.path.insert(1, str(PARENT))
    from worker import predict, snap, write
    from feature_inputs import Inputs, m

    out = root / domain / variant
    with (out / ".test.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        accepted = out / "INDEPENDENT_ACCEPTANCE.json"
        if accepted.is_file():
            return
        m.setup()
        split = PARENT / "SPLIT.json"
        require(digest(split) == SPLIT_SHA, "Frozen split changed")
        rows = read(split)["domains"][domain]["records"]
        selection = check_candidates(out, domain, variant, [r for r in rows if r["split"] == "val"])
        frozen, started = out / "FROZEN.json", out / "TEST_STARTED.json"
        if frozen.exists():
            require(read(frozen) == selection, "Frozen selection changed")
        else:
            write(frozen, selection)
        leaf = out / f"layer_{selection['layer']:02d}"
        with np.load(leaf / "val.npz", allow_pickle=False) as val:
            prob = val["probability"]
            thresholds = [m.stream.select_threshold(val["y"], prob[:,0]),
                          m.stream.select_threshold(val["c"], prob[:,:2].sum(1))]
        path = out / "test.npz"
        if not path.exists():
            require(not started.exists(), "Frozen TEST previously started; no complete prediction archive")
            if domain == "Science":
                import source_cache
                cache_key = digest(source_cache.BASE / "SCIENCE_MANIFEST.json")
                source_cache.LOCAL.mkdir(parents=True, exist_ok=True)
                with (source_cache.LOCAL / (cache_key + ".lock")).open("a") as cache_lock:
                    fcntl.flock(cache_lock, fcntl.LOCK_EX)
                    if not (source_cache.LOCAL / (cache_key + ".json")).is_file():
                        source_cache.ROOT = root
                        (root / "control").mkdir(parents=True, exist_ok=True)
                        source_cache.build(os.environ["HOSTNAME"])
            inputs = Inputs(domain, selection["layer"], ["test"])
            test = inputs.data["test"]
            net = StateModel(inputs.rows["test"][0].shape[-1], variant).cuda()
            net.load_state_dict(torch.load(leaf / "best.pt", map_location="cpu", weights_only=True))
            write(started, dict(selection=selection, time=time.time()))
            prob, _ = predict(net, inputs, "test")
            snap(path, position_id=test.keys, y=test.y, c=test.c, probability=prob,
                 step=prob[:,0], prefix=prob[:,:2].sum(1))
        require(read(started)["selection"] == selection, "TEST archive has another selection")
        ref = split_arrays([r for r in rows if r["split"] == "test"])
        metrics, parts = {}, {}
        with np.load(path, allow_pickle=False) as test:
            q, p = check_archive(test, ref)
            for name, y, sc, threshold in zip(("step", "prefix"), ref[1:3], (q, p), thresholds):
                require(np.array_equal(sc, test[name]), "Saved TEST scores disagree with marginals")
                metrics[name] = m.stream.evaluate_metrics(y, sc, threshold)
                independent = classification(y, sc)
                require(all(abs(metrics[name][k]-independent[k]) < 1e-9 for k in ("AUROC", "AP")),
                        "Independent TEST metrics disagree")
                metrics[name]["BCE"] = independent["BCE"]
                parts[name] = decomposition(y, sc, ref[3], independent["AUROC"])
        prediction_sha = digest(path)
        record = dict(selection=selection, prediction_sha256=prediction_sha, metrics=metrics)
        complete = out / "TEST_COMPLETE.json"
        if complete.exists():
            require(read(complete) == record, "Saved TEST receipt changed")
        else:
            write(complete, record)
        result = dict(status="INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED", model="qwen3_8_27b",
                      domain=domain, configuration=variant, experiment=HERE.name, metrics=metrics,
                      decomposition=parts, selection=selection, positions=len(ref[0]),
                      split_seed=43, training_seed=42, split_sha256=SPLIT_SHA, prediction_sha256=prediction_sha,
                      checks=dict(all64_candidates=True, all64_saved_VAL_recomputed=True,
                                  global_VAL_selection=True, ids_labels_coverage=True, independent_AUROC_AP=True,
                                  finite_valid_NUR=True, TEST_model_replays=0,
                                  additional_model_replay_requirement="WAIVED_BY_DIRECT_HUMAN"))
        write(out / "PUBLIC_NUMERIC_RESULT.json", result)
        write(accepted, result)
        print("ACCEPTED", domain, variant, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("Logic", "Factuality", "Science"))
    parser.add_argument("variant", choices=("age", "content", "both"))
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/qwen_relation/results"))
    args = parser.parse_args()
    finalize(args.output_root / HERE.name, args.domain, args.variant)
