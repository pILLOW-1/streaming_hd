"""Fit one Delta v2 layer on staged RunPod features, using TRAIN and VAL only."""
import argparse
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
PARENT = HERE.with_name("error_state_filter_delta_addressed_memory_sigmoid_seed43_20261210")
SPLIT_SHA = "fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124"


def fit(args, root, leaf):
    import numpy as np
    import torch
    from state_model import StateModel, marginal_bce
    from val_diagnostics import validation_diagnostics

    # The parent supplies verified pools, retained IDs, trajectory batches and VAL ranking.
    sys.path.insert(1, str(PARENT))
    from worker import batches, predict, snap, write
    from feature_inputs import BASE, Inputs, m

    m.setup()
    if m.sha(PARENT / "SPLIT.json") != SPLIT_SHA:
        raise ValueError("The staged parent split differs from the frozen seed-43 manifest")
    if args.domain == "Science":
        import fcntl
        import source_cache

        manifest_sha = source_cache.digest(source_cache.BASE / "SCIENCE_MANIFEST.json")
        source_cache.LOCAL.mkdir(parents=True, exist_ok=True)
        with (source_cache.LOCAL / (manifest_sha + ".lock")).open("a") as header_lock:
            fcntl.flock(header_lock, fcntl.LOCK_EX)
            if not (source_cache.LOCAL / (manifest_sha + ".json")).is_file():
                source_cache.ROOT = root
                (root / "control").mkdir(parents=True, exist_ok=True)
                source_cache.build(os.environ["HOSTNAME"])
    inputs = Inputs(args.domain, args.layer, ["train", "val"])
    train, val = inputs.data["train"], inputs.data["val"]
    if set(train.group) & set(val.group):
        raise ValueError("Overlapping TRAIN and VAL trajectories")
    files = [HERE / name for name in ("train.py", "state_model.py", "val_diagnostics.py")]
    files += [PARENT / name for name in ("worker.py", "feature_inputs.py", "retained_history.py",
                                         "source_cache.py", "direct_io.py", "config.json")]
    files += [BASE / "worker.py", BASE / "a2_original" / "pooling.py", Path(m.a2.__file__)]
    pins = dict(domain=args.domain, layer=args.layer, variant=args.variant,
                training_write="gold_after_scoring_memory_only", validation_write="predictions", split_sha256=SPLIT_SHA,
                code={str(p.relative_to(p.parent.parent)): m.sha(p) for p in files},
                sources=inputs.proof, train=train.pins, val=val.pins)
    model = StateModel(inputs.rows["train"][0].shape[1], variant=args.variant).cuda()
    optimizer = model.make_optimizer(lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(42)
    labels = torch.as_tensor(np.column_stack((train.y, train.c)), device="cuda", dtype=torch.float32)
    offsets = np.r_[0, np.cumsum([len(row) for row in inputs.rows["train"]])]
    epoch, cursor, seen, total, order, best = 1, 0, 0, 0., None, None
    path = leaf / "resume.pt"

    def save():
        m.atomic_torch(path, dict(pins=pins, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  epoch=epoch, cursor=cursor, seen=seen, total=total, order=order,
                                  best=best, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state_all()))

    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["pins"] != pins:
            raise ValueError("Full-state checkpoint disagrees with model, code or input identity")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, cursor, seen, total, order, best = (state[k] for k in ("epoch", "cursor", "seen", "total", "order", "best"))
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        if args.variant in ("content", "both"):
            model.fit_train_statistics(inputs.rows["train"])
        write(leaf / "INPUT_PINS.json", pins)
        save()

    last_save = time.monotonic()
    while epoch <= 100 and (best is None or epoch - 1 - best["epoch"] < 10):
        if order is None:
            order = rng.permutation(len(train.records)).tolist()
        model.train()
        for ids, end in batches(train.records, order, cursor):
            if (root / "STOP").is_file() or time.time() >= args.deadline:
                save()
                return 75
            rows = [inputs.rows["train"][i] for i in ids]
            batch_labels = torch.cat([labels[offsets[i]:offsets[i + 1]] for i in ids])
            optimizer.zero_grad(set_to_none=True)
            events = model.training_batch_events(torch.cat(rows), [len(row) for row in rows], batch_labels)
            loss = marginal_bce(events[:, :2], batch_labels[:, 0], batch_labels[:, 1])
            value = loss.detach().item()
            if not np.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            cursor = end
            seen += len(batch_labels)
            total += value * len(batch_labels)
            if time.monotonic() - last_save >= 30:
                save()
                last_save = time.monotonic()
        if seen != len(train.y):
            raise ValueError("The epoch did not visit each retained TRAIN step once")
        probability, events = predict(model, inputs, "val")
        stats = m.a2.val_stats(val, probability)
        diagnostics = validation_diagnostics(val.records, val.y, val.c, *events[:, :3].T)
        report = dict(epoch=epoch, metrics=stats, diagnostics=diagnostics, mean_train_loss=total / seen)
        write(leaf / "epochs" / f"{epoch:03d}.json", report)
        if best is None or m.a2.rank(stats) > m.a2.rank(best["metrics"]):
            best = report
            m.atomic_torch(leaf / "best.pt", model.state_dict())
            snap(leaf / "val.npz", position_id=val.keys, y=val.y, c=val.c, events=events, probability=probability)
        epoch, cursor, seen, total, order = epoch + 1, 0, 0, 0., None
        save()
        last_save = time.monotonic()
    write(leaf / "DONE.json", dict(best=best, epochs=epoch - 1, split="VAL", variant=args.variant,
                                   layer=args.layer, domain=args.domain, checkpoint_sha256=m.sha(leaf / "best.pt"),
                                   val_prediction_sha256=m.sha(leaf / "val.npz")))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("Logic", "Factuality", "Science"))
    parser.add_argument("layer", type=int, choices=range(1, 65), metavar="LAYER")
    parser.add_argument("variant", choices=("age", "content", "both"))
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/qwen_relation/results"))
    parser.add_argument("--deadline", type=float, default=float("inf"), help="Stop and checkpoint at this Unix time")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import fcntl  # The staged training environment is Linux.
    root = args.output_root / HERE.name
    leaf = root / args.domain / args.variant / f"layer_{args.layer:02d}"
    leaf.mkdir(parents=True, exist_ok=True)
    with (leaf / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (leaf / "DONE.json").is_file():
            return 0
        if (root / "STOP").is_file() or time.time() >= args.deadline:
            return 75
        return fit(args, root, leaf)


if __name__ == "__main__":
    sys.exit(main())
