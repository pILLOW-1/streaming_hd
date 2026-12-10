"""Same training loop as train.py, with a gated, cached TRAIN backend on new layers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import train
from fit_fast import install_val_backend
from train import HERE, PARENT, SPLIT_SHA


def fit(args, root, leaf):
    import numpy as np
    import torch
    from state_model import StateModel, marginal_bce
    from train_fast import GoldHistory, training_events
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
    files += [HERE / name for name in ("fit_train_fast.py", "train_fast.py", "fit_fast.py", "eval_fast.py")]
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
    cache = GoldHistory(train.records, "cuda")
    if not np.array_equal(torch.cat(cache.labels).cpu().numpy(), np.column_stack((train.y, train.c))):
        raise ValueError("Cached TRAIN targets diverged from the verified split")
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
            lengths, history, batch_labels = cache.batch(ids)
            optimizer.zero_grad(set_to_none=True)
            events = training_events(model, torch.cat(rows), lengths, history, kernel=True)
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


if __name__ == "__main__":
    from controller import write
    root = Path("/workspace/qwen_relation/results") / HERE.name
    slot = int(os.environ["DELTA_WORKER_SLOT"])
    domain, layer, arm = sys.argv[1:4]
    leaf = root/domain/arm/f"layer_{int(layer):02d}"
    leaf.mkdir(parents=True, exist_ok=True)
    reports = root/"reports"
    train_gate = reports/f"TRAIN_FAST_GATE_{slot}.json"
    val_gate = reports/f"FAST_GATE_{slot}.json"
    accepted, checked_val = (json.loads(g.read_text()) for g in (train_gate, val_gate))
    if (accepted["status"] != "PASS" or not accepted["parity"]["three_ablation_outputs_gradients_and_Adam"]
        or min(row["reduction"] for row in accepted["rows"]) < .15
        or not checked_val["strict_cuda_path"] or accepted["host"] != os.environ["HOSTNAME"]
        or checked_val["host"] != os.environ["HOSTNAME"]):
        raise ValueError("Missing local numeric and throughput gate")
    pins = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
            ("fit_train_fast.py","train_fast.py","train.py","state_model.py","bench_train_fast.py","eval_fast.py","fit_fast.py")}
    if any(accepted["pins"][k] != pins[k] for k in accepted["pins"]):
        raise ValueError("Candidate or reference differs from the CUDA gate")
    marker = leaf/"TRAINING_BACKEND.json"
    if marker.is_file():
        if json.loads(marker.read_text())["code"] != pins:
            raise ValueError("Previously recorded TRAIN implementation differs")
    else:
        if any((leaf/k).exists() for k in ("VALIDATION_BACKEND.json","resume.pt","INPUT_PINS.json","DONE.json")):
            raise ValueError("The new training backend requires an unstarted candidate")
        write(marker, dict(code=pins, train="cached_gold_triton", val="triton", test="reference",
                           host=os.environ["HOSTNAME"], slot=slot,
                           gates={g.name:hashlib.sha256(g.read_bytes()).hexdigest() for g in (train_gate,val_gate)}))
    install_val_backend()
    train.fit = fit
    sys.exit(train.main())
