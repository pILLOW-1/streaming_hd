"""Select a coherent Step/Prefix ensemble from archived VAL predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rank(metrics):
    return metrics["mean_AUROC"], metrics["mean_AP"], -metrics["mean_BCE"]


def read_bank(root, name, domain, expected, identity=None):
    members = {}
    if not expected:
        raise ValueError("No layers requested")
    for layer in sorted(expected):
        leaf = root / f"layer_{layer:02d}"
        done = json.loads((leaf / "DONE.json").read_text())
        if done["domain"] != domain or done["layer"] != layer:
            raise ValueError(f"Incorrect archive identity in {leaf}")
        for field, filename in (("checkpoint_sha256", "best.pt"), ("val_prediction_sha256", "val.npz")):
            if digest(leaf / filename) != done[field]:
                raise ValueError(f"Archive hash differs for {leaf / filename}")
        with np.load(leaf / "val.npz", allow_pickle=False) as z:
            keys, step, prefix = (z[key] for key in ("position_id", "y", "c"))
            if identity is None:
                if (keys.ndim != 1 or not len(keys) or len(np.unique(keys)) != len(keys)
                        or not np.isin(step, [0, 1]).all() or not np.isin(prefix, [0, 1]).all()
                        or step.shape != keys.shape or prefix.shape != keys.shape or (step > prefix).any()):
                    raise ValueError("Invalid VAL positions or labels")
                identity = keys, step, prefix
            elif not all(np.array_equal(a,b) for a,b in zip(identity, (keys,step,prefix))):
                raise ValueError(f"VAL rows differ for {leaf}")
            probability = z["probability"].astype(np.float64, copy=False)
        if (probability.shape != (len(keys),3) or not np.isfinite(probability).all()
                or np.min(probability) < -2e-6 or np.max(probability) > 1+2e-6
                or not np.allclose(probability.sum(axis=1), 1, atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid three-state probability in {leaf}")
        q, p = probability[:, 0], probability[:, :2].sum(axis=1)
        auc = roc_auc_score(step, q), roc_auc_score(prefix, p)
        reported = done["metrics"]
        if max(abs(reported[k]-v) for k,v in zip(("step_AUROC","prefix_AUROC"), auc)) > 1e-7:
            raise ValueError(f"Saved VAL AUROC differs in {leaf}")
        members[f"{name}/{layer}"] = (done, probability)
    return members, identity


def ordered_members(bank):
    def order(key):
        def value(member):
            item = bank[member][0]
            metrics = item["metrics"]
            score = rank(metrics) if key == "joint" else (metrics[key + "_AUROC"], *rank(metrics))
            return (*score, -item["layer"])
        return sorted(bank, key=value, reverse=True)
    return {key:order(key) for key in ("joint", "step", "prefix")}


def pilot_layers(bank):
    orders = ordered_members(bank)
    chosen = set(orders["joint"][:4] + orders["step"][:2] + orders["prefix"][:2])
    return sorted(bank[key][0]["layer"] for key in chosen)


def mean_probabilities(names, predictions):
    if not names:
        raise ValueError("No ensemble members")
    return sum((predictions[n] for n in names)) / len(names)


def inherited_probability(probs):
    remaining = probs[:,1] + probs[:,2]
    return np.divide(probs[:,1], remaining, out=np.zeros_like(remaining), where=remaining>0)


def score_bundle(bundle, predictions):
    q_array = mean_probabilities(bundle["step_members"], predictions)
    p_array = mean_probabilities(bundle["prefix_members"], predictions)
    q = q_array[:,0]
    if bundle["step_members"] == bundle["prefix_members"]:
        return q, p_array[:,:2].sum(axis=1)
    return q, q + (1-q) * inherited_probability(p_array)


def select(banks, identity):
    _, y, c = identity
    reference = ordered_members(banks["base"])["joint"][0]
    ref = banks["base"][reference][0]["metrics"]
    control = np.array([ref["step_AUROC"], ref["prefix_AUROC"]])
    reports = []
    for name, bank in banks.items():
        orders = ordered_members(bank)
        groups = set()
        for ordered in orders.values():
            for width in (1,4,8):
                if len(ordered) >= width:
                    groups.add(tuple(sorted(ordered[:width])))
        predictions = {key:value[1] for key,value in bank.items()}
        averages = {g:mean_probabilities(g,predictions) for g in groups}
        q_aucs = {g:float(roc_auc_score(y,p[:,0])) for g,p in averages.items()}
        for sg in sorted(groups):
            for pg in sorted(groups):
                q = averages[sg][:,0]
                p = averages[pg]
                prefix = p[:,:2].sum(axis=1) if sg==pg else q+(1-q)*inherited_probability(p)
                auc = np.array([q_aucs[sg],float(roc_auc_score(c,prefix))])
                gain = auc-control
                reports.append(dict(family=name,step_members=list(sg),prefix_members=list(pg),
                                    step_AUROC=auc[0],prefix_AUROC=auc[1],min_gain=min(gain),
                                    mean_gain=float(gain.mean()),unique_members=len(set(sg+pg))))
    best = max(reports,key=lambda r:(r["min_gain"],r["mean_gain"],-r["unique_members"]))
    return best, reports, reference


def load_family_groups(path, domain, identity):
    """Use the split author's grouping key; never infer a question family from row order."""
    keys,_,_ = identity
    obj=json.loads(path.read_text())
    rows = [r for r in obj["domains"][domain]["records"] if r["split"]=="val"]
    by_key = {}
    for row in rows:
        family = next((row[k] for k in ("group_id","question_family","question_family_id","group","family_id","question_group") if row.get(k) is not None),None)
        if family is None:
            return None
        for i in row["retained_original_step_ids"]:
            key = f"{row['sample_id']}:{i}"
            if key in by_key:
                raise ValueError("Duplicate VAL manifest position")
            by_key[key] = str(family)
    if set(by_key) != set(keys.tolist()):
        raise ValueError("VAL manifest/score coverage differs")
    return np.array([int.from_bytes(hashlib.sha256(by_key[k].encode()).digest()[:4],"big")%3 for k in keys])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--domain",required=True)
    parser.add_argument("--base",type=Path,required=True,help="Parent of the 64 archived layer directories")
    parser.add_argument("--relation",type=Path,help="Parent of the requested residual layer directories")
    parser.add_argument("--split",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base, ids=read_bank(args.base,"base",args.domain,range(1,65))
    banks={"base":base}
    pilots=pilot_layers(base)
    if args.relation is not None:
        banks["relation"],_=read_bank(args.relation,"relation",args.domain,pilots,ids)
    winner, candidates, reference=select(banks,ids)
    all_members={k:v for b in banks.values() for k,v in b.items()}
    member_pins={}
    for k in sorted(set(winner["step_members"]+winner["prefix_members"])):
        d=all_members[k][0]
        member_pins[k]={field:d[field] for field in ("layer","epoch","arm","checkpoint_sha256","val_prediction_sha256")}
    folds=load_family_groups(args.split,args.domain,ids) if args.split else None
    fold_scores=[]
    if folds is not None:
        predictions={k:v[1] for k,v in all_members.items()}
        q,p=score_bundle(winner,predictions)
        b=predictions[reference]
        for fold in np.unique(folds):
            m=folds==fold
            fold_scores.append({"fold":int(fold),"positions":int(m.sum()),"gain":[
                float(roc_auc_score(y[m],a[m])-roc_auc_score(y[m],z[m])) if len(np.unique(y[m]))==2 else None
                for y,a,z in ((ids[1],q,b[:,0]),(ids[2],p,b[:,:2].sum(axis=1)))]})
    result=dict(domain=args.domain,status="VAL_ONLY",reference=reference,reference_metrics=base[reference][0]["metrics"],
                reference_layers=64,residual_pilot_layers=pilots,selection=winner,selected_members=member_pins,
                positions=len(ids[0]),families=list(banks),candidates=candidates,question_family_fold_scores=fold_scores,
                split_manifest_sha256=digest(args.split) if args.split else None)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.out.with_suffix(".pending")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.out)
    print(json.dumps({k:result[k] for k in ("domain","reference","residual_pilot_layers","selection","positions")}))

if __name__=="__main__":
    main()
