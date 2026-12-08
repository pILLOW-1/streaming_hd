"""Fit two regularized observation heads using only retained TRAIN positions."""
import argparse
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from kernel_model import LANDMARKS, StateModel
from select_gain import digest, rank


def choose_landmarks(lengths):
    if sum(lengths) < LANDMARKS or min(lengths) < 1:
        raise ValueError("TRAIN lacks enough valid positions for distinct landmarks")
    rng = np.random.default_rng(42)
    selected = {}
    while sum(map(len,selected.values())) < LANDMARKS:
        for i in rng.permutation(len(lengths)):
            i = int(i)
            used = selected.setdefault(i, [])
            if len(used) == lengths[i]:
                continue
            j = int(rng.integers(lengths[i]))
            while j in used:
                j = int(rng.integers(lengths[i]))
            used.append(j)
            if sum(map(len,selected.values())) == LANDMARKS:
                break
    return selected


@torch.inference_mode()
def initialize(net, rows, parent):
    net.step_weight.copy_(parent["step.weight"])
    net.step_bias.copy_(parent["step.bias"])
    landmarks = choose_landmarks([len(r) for r in rows])
    samples = [[],[],[]]
    for i, ix in landmarks.items():
        features, _ = net.views(rows[i])
        for dst, f in zip(samples, features):
            dst.append(f[ix])
    for k, pieces in enumerate(samples):
        a = torch.cat(pieces)
        net.landmarks[k].copy_(a)
        distances = (1 - a @ a.T).clamp_min(0)
        row_ix, col_ix = torch.triu_indices(LANDMARKS,LANDMARKS,1,device=a.device)
        net.bandwidth[k].copy_(distances[row_ix,col_ix].median().clamp_min(.01))
    return landmarks


def matrix(net, rows):
    output = np.empty((sum(map(len,rows)), net.center.numel()),np.float32)
    start = 0
    with torch.inference_mode():
        for row in rows:
            n = len(row)
            output[start:start+n] = net.features(row).cpu().numpy()
            start += n
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite observation features")
    return output


def fit_heads(net, rows, labels):
    x = matrix(net,rows)
    mu = x.mean(axis=0,dtype=np.float64).astype(np.float32)
    sd = x.std(axis=0,dtype=np.float64).clip(min=.02).astype(np.float32)
    x -= mu
    x /= sd
    y, c = np.asarray(labels.y), np.asarray(labels.c)
    starts = np.r_[0, np.cumsum([len(r) for r in rows])[:-1]]
    if len(x) != len(y) or len(x) != len(c):
        raise ValueError("TRAIN features disagree with labels")
    conditional = y == 0
    conditional[starts] = False
    masks = (np.ones(len(y),bool),conditional)
    with torch.no_grad():
        net.center.copy_(torch.as_tensor(mu))
        net.scale.copy_(torch.as_tensor(sd))
        for i, (target, mask) in enumerate(zip((y,c),masks)):
            if len(np.unique(target[mask])) != 2:
                raise ValueError("An observation head has only one TRAIN target class")
            lr = LogisticRegression(C=.05,solver="lbfgs",max_iter=1000,tol=1e-6)
            with threadpool_limits(limits=2), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                lr.fit(x[mask],target[mask])
            net.classifier.weight[i].copy_(torch.from_numpy(lr.coef_[0]))
            net.classifier.bias[i].copy_(torch.tensor(lr.intercept_[0]))
    return [int(mask.sum()) for mask in masks]


def train(args, ref, inputs_cls):
    import fcntl
    old = args.bank / f"layer_{args.layer:02d}"
    parent = ref.m.rd(old/"DONE.json")
    all_old = [ref.m.rd(args.bank / f"layer_{j:02d}"/"DONE.json") for j in range(1,65)]
    if (any(x["domain"] != args.domain or x["layer"] != j for j,x in enumerate(all_old,1))
            or parent != max(all_old,key=lambda p:rank(p["metrics"]))
            or digest(old/"best.pt") != parent["checkpoint_sha256"]
            or digest(old/"val.npz") != parent["val_prediction_sha256"]):
        raise ValueError("Observation model needs the original joint-VAL layer")
    leaf = args.output / old.name
    leaf.mkdir(exist_ok=True,parents=True)
    lock = (leaf/".fit.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    here = Path(__file__).parent
    pins = {name:digest(here/name) for name in ("kernel_model.py","fit_kernel.py","sampled_tokens.py")}
    pins.update(parent=parent["checkpoint_sha256"],parent_VAL=parent["val_prediction_sha256"],
                split=digest(args.reference/"SPLIT.json"))
    if (leaf/"DONE.json").exists():
        old_done = ref.m.rd(leaf/"DONE.json")
        if (old_done["pins"]!=pins or digest(leaf/"best.pt")!=old_done["checkpoint_sha256"]
                or digest(leaf/"val.npz")!=old_done["val_prediction_sha256"]):
            raise ValueError("Existing observation fit has different identity")
        return
    data = inputs_cls(args.domain,args.layer,["train","val"],old/"best.pt",device=args.device,cache_dir=args.cache)
    tr,va = data.data["train"],data.data["val"]
    if not set(tr.group).isdisjoint(va.group):
        raise ValueError("TRAIN and VAL families overlap")
    net = StateModel().to(args.device).eval()
    chosen = initialize(net,data.rows["train"],torch.load(old/"best.pt",map_location="cpu",weights_only=True))
    count = fit_heads(net,data.rows["train"],tr)
    chunks = []
    with torch.inference_mode():
        for row in data.rows["val"]:
            chunks.append(net.forward_batch_events(row,[len(row)]).cpu().numpy())
    probabilities = ref.probability_array(np.concatenate(chunks))
    with np.load(old/"val.npz",allow_pickle=False) as val:
        for key,value in (("position_id",va.keys),("y",va.y),("c",va.c)):
            if not np.array_equal(val[key],value):
                raise ValueError("Different VAL manifest coverage")
    stats = ref.m.a2.val_stats(va,probabilities)
    ref.write(leaf/"INPUT_PINS.json",dict(files=pins,sources=data.proof,landmarks=chosen))
    ref.m.atomic_torch(leaf/"best.pt",{k:v.cpu() for k,v in net.state_dict().items()})
    ref.snap(leaf/"val.npz",probability=probabilities,y=va.y,c=va.c,position_id=va.keys)
    ref.write(leaf/"DONE.json",dict(domain=args.domain,layer=args.layer,arm="KernelStateObservation",
              epoch=1,metrics=stats,pins=pins,train_counts=count,checkpoint_sha256=digest(leaf/"best.pt"),
              val_prediction_sha256=digest(leaf/"val.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("reference","bank","output","cache"):
        parser.add_argument("--"+k,type=Path,required=k!="cache")
    parser.add_argument("--domain",required=True)
    parser.add_argument("--layer",type=int,required=True)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    sys.path.insert(0,str(args.reference.resolve()))
    import worker as ref
    from sampled_tokens import TokenInputs
    ref.m.setup()
    train(args,ref,TokenInputs)
