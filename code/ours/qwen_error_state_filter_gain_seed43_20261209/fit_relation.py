"""TRAIN/VAL fit for one independently owned, VAL-nominated residual layer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from select_gain import digest, pilot_layers


ARM = "ErrorStateFilterRelationResidualTrajectory"
SRC = Path(__file__).resolve().parent


def nominated_layers(bank, domain):
    members = {}
    for layer in range(1, 65):
        done = json.loads((bank/f"layer_{layer:02d}"/"DONE.json").read_text())
        if done["domain"] != domain or done["layer"] != layer:
            raise ValueError(f"Wrong reference identity for layer {layer}")
        members[str(layer)] = done, None
    return pilot_layers(members)


def copy_atomic(src, dest):
    tmp = dest.with_name(dest.name + ".copy.pending")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def validate_digests(leaf, done):
    for filename, field in (("best.pt", "checkpoint_sha256"), ("val.npz", "val_prediction_sha256")):
        if digest(leaf/filename) != done[field]:
            raise ValueError(f"{filename} does not match the archive receipt in {leaf}")


def fit(domain, layer, source, leaf, previous, ref, network, torch, device, deadline,
        code_pins, target_epochs=100, patience=10):
    """Caller owns the layer lock. Return 75 when the resumable budget expires."""
    train_recipe = ref.m
    train_recipe.setup()
    previous_digest = digest(source/"DONE.json")
    validate_digests(source, previous)
    if previous["arm"] != ref.ARM or previous["domain"] != domain or previous["layer"] != layer:
        raise ValueError("Warm start does not identify the original arm/domain/layer")
    if (leaf/"DONE.json").exists():
        finished = train_recipe.rd(leaf/"DONE.json")
        if (finished["warm_start_done_sha256"] != previous_digest or finished["arm"] != ARM
                or finished["files"] != code_pins):
            raise ValueError("Existing layer output has a different training identity")
        validate_digests(leaf, finished)
        return 0
    if time.time() >= deadline:
        return 75
    inputs = ref.Inputs(domain, layer, ["train", "val"])
    train, val = inputs.data["train"], inputs.data["val"]
    if set(train.group) & set(val.group):
        raise ValueError("Training and validation groups overlap")
    correction_mask = ref.correction_positions(val.records)
    pins = dict(domain=domain, layer=layer, files=code_pins, sources=inputs.proof,
                warm_start_done_sha256=previous_digest, rank=8, target_epochs=target_epochs, patience=patience,
                pooling="step_exp", history="ordered_retained_original_step_ids_only")
    ref.write(leaf/"INPUT_PINS.json", pins)
    rng = np.random.default_rng(42)
    width = inputs.rows["train"][0].shape[-1]
    net = network.StateModel(width, rank=8).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001)
    is_cuda = torch.device(device).type == "cuda"
    state_path = leaf/"resume.pt"
    epoch, cursor, order, seen, loss_sum = 1, 0, None, 0, 0.
    best, slot = None, 0

    def snapshot():
        train_recipe.atomic_torch(state_path, dict(
            model=net.state_dict(), optimizer=opt.state_dict(), pins=pins, epoch=epoch, cursor=cursor,
            order=order, seen=seen, loss_sum=loss_sum, best=best, slot=slot,
            order_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if is_cuda else []))

    def capture_weights():
        train_recipe.atomic_torch(leaf/f"best.{slot}.pt",
                                  {k:v.detach().cpu().clone() for k,v in net.state_dict().items()})

    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["pins"] != pins:
            raise ValueError("Cannot resume across a different input or method identity")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch, cursor, order, seen, loss_sum, best, slot = (
            state[k] for k in ("epoch", "cursor", "order", "seen", "loss_sum", "best", "slot"))
        rng.bit_generator.state = state["order_rng"]
        torch.set_rng_state(state["torch_rng"])
        if is_cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        baseline = torch.load(source/"best.pt", map_location="cpu", weights_only=True)
        pending = net.load_state_dict(baseline, strict=False)
        expected = {"step_relation.project.weight", "step_relation.readout.weight",
                    "prefix_relation.project.weight", "prefix_relation.readout.weight"}
        if pending.unexpected_keys or set(pending.missing_keys) != expected:
            raise ValueError("Warm start must cover precisely the three existing linear heads")
        if net.step_relation.readout.weight.count_nonzero() or net.prefix_relation.readout.weight.count_nonzero():
            raise ValueError("Epoch zero must exactly reproduce the parent model")
        # Algebraically identical at epoch zero; use archived predictions once.
        with np.load(source/"val.npz", allow_pickle=False) as archive:
            for k, value in (("position_id", val.keys), ("y", val.y), ("c", val.c)):
                if not np.array_equal(value, archive[k]):
                    raise ValueError(f"Epoch-zero VAL {k} differs from the archive")
            stats = train_recipe.a2.val_stats(val, archive["probability"])
            correction = ref.val_correction_rho(archive["rho"], val.c, correction_mask)
        for metric in ("mean_AUROC","mean_AP","mean_BCE","step_AUROC","prefix_AUROC"):
            if not np.isclose(stats[metric], previous["metrics"][metric], rtol=0, atol=1e-7):
                raise ValueError(f"Epoch-zero VAL {metric} disagrees with the parent")
        best = dict(epoch=0, metrics=stats, val_correction_rho=correction)
        capture_weights()
        copy_atomic(source/"val.npz", leaf/f"val.{slot}.npz")
        snapshot()

    y = torch.as_tensor(train.y, device=device, dtype=torch.float)
    c = torch.as_tensor(train.c, device=device, dtype=torch.float)
    ends = np.r_[0, np.cumsum([len(r["retained_original_step_ids"]) for r in train.records])]
    if len(y) != ends[-1] or len(y) != len(c):
        raise ValueError("TRAIN features and targets have different retained position counts")
    last_save = time.time()
    while epoch <= target_epochs and epoch-1-best["epoch"] < patience:
        if order is None:
            order = rng.permutation(len(train.records)).tolist()
        net.train()
        for ids, end in ref.batches(train.records, order, cursor):
            if time.time() >= deadline:
                snapshot()
                return 75
            opt.zero_grad(set_to_none=True)
            indices = np.concatenate([np.arange(ends[i], ends[i+1]) for i in ids])
            indices = torch.as_tensor(indices, device=device)
            pred = ref.scores(net, inputs.rows["train"], ids)
            loss = network.marginal_bce(pred[:, :2], y[indices], c[indices])
            loss.backward()
            value = float(loss.detach())
            if not np.isfinite(value):
                raise FloatingPointError("Nonfinite loss; last saved full state preserved")
            opt.step()
            cursor = end
            seen += len(indices)
            loss_sum += len(indices)*value
            if time.time()-last_save >= 30:
                snapshot()
                last_save = time.time()
        if seen != len(y):
            raise ValueError("TRAIN epoch did not cover all retained positions")
        if time.time() >= deadline:
            snapshot()
            return 75
        probabilities, rho = ref.predict(net, inputs, "val")
        stats = train_recipe.a2.val_stats(val, probabilities)
        if not all(np.isfinite(train_recipe.a2.rank(stats))):
            raise FloatingPointError("Nonfinite VAL selection metrics")
        if train_recipe.a2.rank(stats) > train_recipe.a2.rank(best["metrics"]):
            # Write the alternate slot first. Interrupted writes leave the
            # previous resume checkpoint and its selected slot intact.
            slot = 1-slot
            capture_weights()
            ref.snap(leaf/f"val.{slot}.npz", probability=probabilities, rho=rho,
                     position_id=val.keys, y=val.y, c=val.c)
            best = dict(epoch=epoch, metrics=stats, val_correction_rho=ref.val_correction_rho(rho,val.c,correction_mask))
        ref.write(leaf/"PROGRESS.json", dict(epoch=epoch, best_epoch=best["epoch"], metrics=stats,
                                             train_position_weighted_batch_loss=loss_sum/seen))
        epoch, cursor, order, seen, loss_sum = epoch+1, 0, None, 0, 0.
        snapshot()
        last_save = time.time()
    copy_atomic(leaf/f"best.{slot}.pt", leaf/"best.pt")
    copy_atomic(leaf/f"val.{slot}.npz", leaf/"val.npz")
    ref.write(leaf/"DONE.json", dict(best, domain=domain, layer=layer, arm=ARM, trained_epochs=epoch-1,
                                     files=code_pins, warm_start_done_sha256=previous_digest,
                                     checkpoint_sha256=digest(leaf/"best.pt"), val_prediction_sha256=digest(leaf/"val.npz")))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--list-layers", action="store_true")
    args = parser.parse_args()
    bank = args.bank.resolve(strict=True)
    selected = nominated_layers(bank, args.domain)
    if args.list_layers:
        print(json.dumps(selected))
        return 0
    if args.deadline is None or not np.isfinite(args.deadline) or args.reference is None or args.output is None:
        parser.error("--reference, --layer, --output and finite --deadline are required for training")
    if args.layer not in selected:
        parser.error(f"layer {args.layer} is outside prespecified VAL pilot {selected}")
    reference = args.reference.resolve(strict=True)
    output = args.output.resolve()
    if any(output == root or root in output.parents or output in root.parents for root in (bank,reference)):
        raise ValueError("Output must be a separate directory from both reference code and checkpoint bank")
    sys.path.insert(0, str(reference))
    import fcntl
    import torch
    import state_model
    import worker as ref
    import relation_model
    if (Path(ref.__file__).resolve() != reference/"worker.py"
            or Path(state_model.__file__).resolve() != reference/"state_model.py"
            or Path(relation_model.__file__).resolve() != SRC/"relation_model.py"):
        raise RuntimeError("Unexpected training module resolution")
    files = {name:digest(SRC/name) for name in ("fit_relation.py", "relation_model.py","select_gain.py")}
    for name in ("worker.py","state_model.py","retained_history.py","feature_inputs.py","direct_io.py",
                 "source_cache.py","config.json","SPLIT.json"):
        files[f"reference/{name}"] = digest(reference/name)
    files["original/pooling.py"] = digest(ref.BASE/"a2_original/pooling.py")
    leaf = output/f"layer_{args.layer:02d}"
    leaf.mkdir(parents=True, exist_ok=True)
    source = bank/leaf.name
    with (leaf/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fit(args.domain, args.layer, source, leaf, ref.m.rd(source/"DONE.json"), ref,
                   relation_model, torch, "cuda", args.deadline, files)


if __name__ == "__main__":
    sys.exit(main())
