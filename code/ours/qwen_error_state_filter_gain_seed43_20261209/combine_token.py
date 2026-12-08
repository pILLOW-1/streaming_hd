"""Compare the token residual with the preselected pooled filter on VAL."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from select_gain import digest, inherited_probability, mean_probabilities, read_bank, score_bundle


def fused_scores(recipe,predictions):
    if "token_blend" not in recipe:
        return score_bundle(recipe,predictions)
    blend=recipe["token_blend"]
    token=predictions[blend["member"]]
    s,pw=blend["step_weight"],blend["inherited_weight"]
    q=token[:,0] if s==1 else (1-s)*mean_probabilities(blend["pooled_step"],predictions)[:,0]+s*token[:,0]
    if s==pw==1:
        return q,token[:,:2].sum(axis=1)
    k=inherited_probability(token)
    if pw!=1:
        pool=mean_probabilities(blend["pooled_inherited"],predictions)
        k=(1-pw)*inherited_probability(pool)+pw*k
    return q,q+(1-q)*k


def main():
    parser=argparse.ArgumentParser()
    for field in ("pooled-val","base","token","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--relation",type=Path)
    parser.add_argument("--split",type=Path)
    args=parser.parse_args()
    r=json.loads(args.pooled_val.read_text())
    if r["status"]!="VAL_ONLY":
        raise ValueError("Expected a pooled VAL receipt")
    domain=r["domain"]
    current=r["selection"]
    members={}
    ids=None
    for family in ("base","relation"):
        keep=[int(key.split("/")[1]) for key in r["selected_members"] if key.startswith(family+"/")]
        if keep:
            bank,ids=read_bank(getattr(args,family),family,domain,keep,ids)
            for key,(done,_) in bank.items():
                if any(done[f]!=v for f,v in r["selected_members"][key].items()):
                    raise ValueError("Pooled validation source changed")
            members.update(bank)
    layer=int(r["reference"].split("/")[1])
    token_bank,ids=read_bank(args.token,"token",domain,[layer],ids)
    t=f"token/{layer}"
    members.update(token_bank)
    preds={k:v[1] for k,v in members.items()}
    reference=np.array([r["reference_metrics"][k+"_AUROC"] for k in ("step","prefix")])
    tested=[]
    for s in (0.,.5,1.):
        for w in (0.,.5,1.):
            if s==w==0:
                continue
            old_s=current["step_members"] if s!=1 else []
            old_p=current["prefix_members"] if w!=1 else []
            recipe=dict(family="token_blend",step_members=sorted(set(old_s+([t] if s else []))),
                        prefix_members=sorted(set(old_p+([t] if w else []))),
                        token_blend=dict(member=t,pooled_step=old_s,pooled_inherited=old_p,
                                         step_weight=s,inherited_weight=w))
            q,p=fused_scores(recipe,preds)
            a=np.array([roc_auc_score(ids[1],q),roc_auc_score(ids[2],p)])
            delta=a-reference
            recipe.update(step_AUROC=float(a[0]),prefix_AUROC=float(a[1]),min_gain=float(delta.min()),
                          mean_gain=float(delta.mean()),unique_members=len(set(recipe["step_members"]+recipe["prefix_members"])))
            tested.append(recipe)
    r["candidates"].extend(tested)
    winner=max(r["candidates"],key=lambda a:(a["min_gain"],a["mean_gain"],-a["unique_members"]))
    r["selection"]=winner
    r["selected_members"]={k:{field:members[k][0][field] for field in ("layer","epoch","arm","checkpoint_sha256","val_prediction_sha256")}
                           for k in sorted(set(winner["step_members"]+winner["prefix_members"]))}
    r["families"].append("token")
    r["pooled_validation_sha256"]=digest(args.pooled_val)
    r["token_layer"]=layer
    r["pooled_question_family_fold_scores"]=r.pop("question_family_fold_scores",[])
    r["question_family_fold_scores"]=[]
    if args.split:
        from select_gain import load_family_groups
        if r.get("split_manifest_sha256") not in (None,digest(args.split)):
            raise ValueError("VAL group manifest changed")
        folds=load_family_groups(args.split,domain,ids)
        if folds is not None:
            base, _=read_bank(args.base,"base",domain,[layer],ids)
            old=base[r["reference"]][1]
            q,p=fused_scores(winner,preds)
            for f in np.unique(folds):
                m=folds==f
                delta=[float(roc_auc_score(y[m],a[m])-roc_auc_score(y[m],b[m])) if len(np.unique(y[m]))==2 else None
                       for y,a,b in ((ids[1],q,old[:,0]),(ids[2],p,old[:,:2].sum(1)))]
                r["question_family_fold_scores"].append(dict(fold=int(f),positions=int(m.sum()),gain=delta))
    tmp=args.out.with_suffix(".pending")
    tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.out)
    print(json.dumps(dict(domain=domain,winner=winner)))

if __name__=="__main__":
    main()
