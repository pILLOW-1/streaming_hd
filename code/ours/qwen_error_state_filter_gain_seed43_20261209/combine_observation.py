"""Evaluate a supplementary observation head on the same frozen VAL positions."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from combine_token import fused_scores
from select_gain import digest, load_family_groups, read_bank


def evaluate(args):
    pooled = json.loads(args.pooled_val.read_text())
    prior = json.loads(args.prior_val.read_text())
    split_sha = digest(args.split)
    if (prior["status"] != "VAL_ONLY" or pooled["status"] != "VAL_ONLY"
            or prior["domain"] != pooled["domain"] or prior["pooled_validation_sha256"] != digest(args.pooled_val)
            or prior["split_manifest_sha256"] != split_sha or pooled["split_manifest_sha256"] != split_sha):
        raise ValueError("Observation comparison requires the same frozen VAL sources")
    domain = prior["domain"]
    layer = int(prior["reference"].split("/")[1])
    key = f"kernel/{layer}"
    required = set(pooled["selected_members"]) | set(prior["selected_members"]) | {prior["reference"],key}
    ids = None
    scores, pin = {}, {}
    for source in ("base","relation","token","kernel"):
        chosen = [int(k.split("/")[1]) for k in required if k.startswith(source+"/")]
        if chosen:
            bank,ids = read_bank(getattr(args,source),source,domain,chosen,ids)
            for k,(receipt,arr) in bank.items():
                pin[k] = {f:receipt[f] for f in ("arm","layer","epoch","checkpoint_sha256","val_prediction_sha256")}
                scores[k] = arr
                for earlier in (pooled,prior):
                    if k in earlier["selected_members"] and pin[k] != earlier["selected_members"][k]:
                        raise ValueError("Earlier VAL selection member has changed")
    ref = scores[prior["reference"]]
    y,c = ids[1:]
    original = np.array([roc_auc_score(y,ref[:,0]),roc_auc_score(c,ref[:,:2].sum(1))])
    for sw in (0.,.25,.5):
        for pw in (0.,.25,.5):
            if max(sw,pw)==0:
                continue
            old = pooled["selection"]
            sgroup,pgroup = old["step_members"],old["prefix_members"]
            cand = dict(family="kernel_observation_blend",step_members=sorted(set(sgroup+([key] if sw else []))),
                        prefix_members=sorted(set(pgroup+([key] if pw else []))),
                        token_blend=dict(member=key,pooled_step=sgroup,pooled_inherited=pgroup,
                                         step_weight=sw,inherited_weight=pw))
            q,p = fused_scores(cand,scores)
            current = np.array([roc_auc_score(y,q),roc_auc_score(c,p)])
            delta = current-original
            cand.update(step_AUROC=float(current[0]),prefix_AUROC=float(current[1]),
                        min_gain=float(delta.min()),mean_gain=float(delta.mean()),
                        unique_members=len(set(cand["step_members"]+cand["prefix_members"])))
            prior["candidates"].append(cand)
    best = max(prior["candidates"],key=lambda a:(a["min_gain"],a["mean_gain"],-a["unique_members"]))
    prior["selection"] = best
    prior["selected_members"] = {k:pin[k] for k in sorted(set(best["step_members"]+best["prefix_members"]))}
    prior["families"].append("kernel")
    prior["prior_validation_sha256"] = digest(args.prior_val)
    prior["question_family_fold_scores"] = []
    q,p = fused_scores(best,scores)
    folds = load_family_groups(args.split,domain,ids)
    for f in np.unique(folds) if folds is not None else ():
        m = folds==f
        delta = [float(roc_auc_score(t[m],a[m])-roc_auc_score(t[m],b[m])) if len(np.unique(t[m]))==2 else None
                 for t,a,b in ((y,q,ref[:,0]),(c,p,ref[:,:2].sum(1)))]
        prior["question_family_fold_scores"].append(dict(fold=int(f),positions=int(m.sum()),gain=delta))
    tmp = args.out.with_suffix(".pending")
    tmp.write_text(json.dumps(prior,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.out)
    print(json.dumps(dict(domain=domain,winner=best)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("pooled-val","prior-val","base","relation","token","kernel","split","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    evaluate(parser.parse_args())
