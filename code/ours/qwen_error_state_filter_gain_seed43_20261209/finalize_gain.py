"""Freeze one VAL-selected ensemble, perform its single TEST evaluation, and audit saved scores."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from select_gain import digest
from combine_token import fused_scores


def js(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp=path.with_name(path.name+f".{os.getpid()}.part")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temp.replace(path)


def save(path, **data):
    temp=path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    temp.replace(path)


def rows_and_history(split, domain, part="test"):
    rows=[r for r in split["domains"][domain]["records"] if r["split"]==part]
    keys, sy, py, hist=[],[],[],[]
    for r in rows:
        ids=r["retained_original_step_ids"]
        y,c=r["step_hallucination"],r["prefix_hallucination"]
        if not len(ids)==len(y)==len(c) or not ids or any(a>=b for a,b in zip(ids,ids[1:])):
            raise ValueError(f"Invalid {part} trajectory in split manifest")
        prior=False
        for i,a,b in zip(ids,y,c):
            if a not in (0,1) or b not in (0,1) or a>b:
                raise ValueError(f"Invalid {part} labels")
            keys.append(f"{r['sample_id']}:{i}")
            sy.append(a)
            py.append(b)
            hist.append(prior)
            prior=prior or b==1
    if not keys or len(set(keys))!=len(keys):
        raise ValueError(f"Expected unique supervised {part} rows")
    return tuple(map(np.asarray,(keys,sy,py,hist)))


def rank_auc(y,p):
    pos=y==1
    n=int(pos.sum())
    m=len(y)-n
    if not n or not m:
        return None
    return float((rankdata(np.asarray(p,dtype=np.float64),method="average")[pos].sum()-n*(n+1)/2)/(n*m))


def measure(y,p,h):
    au=rank_auc(y,p)
    if au is None or abs(au-roc_auc_score(y,p))>1e-12:
        raise ValueError("Rank-sum verification failed")
    pre=(y==1)|~h
    post=(y==1)|h
    a,b=rank_auc(y[pre],p[pre]),rank_auc(y[post],p[post])
    r=float(h[y==0].mean())
    if a is not None and b is not None and abs(au-((1-r)*a+r*b))>1e-11:
        raise ValueError("AUROC decomposition failed")
    return dict(AUROC=au,AP=float(average_precision_score(y,p)),A_pre=a,A_post=b,r=r,
                positions=len(y),positives=int(y.sum()),post_negatives=int(((y==0)&h).sum()))


def freeze(args):
    val=js(args.val)
    if val["status"]!="VAL_ONLY" or val["domain"]!=args.domain or val["reference_layers"]!=64:
        raise ValueError("Unexpected selection receipt")
    if val.get("split_manifest_sha256") != digest(args.split):
        raise ValueError("Split manifest mismatch")
    winner=max(val["candidates"],key=lambda r:(r["min_gain"],r["mean_gain"],-r["unique_members"]))
    if winner!=val["selection"] or set(val["selected_members"])!=set(winner["step_members"]+winner["prefix_members"]):
        raise ValueError("Winner does not match declared selector")
    frozen=dict(domain=args.domain,configuration="SelectedErrorStateFilterGain",selection=winner,
                members=val["selected_members"],validation_sha256=digest(args.val),
                split_sha256=digest(args.split),history="retained_original_step_ids",test_evaluations_per_domain=1)
    val_rows=rows_and_history(js(args.split),args.domain,"val")
    probabilities={}
    for name,meta in frozen["members"].items():
        kind,layer=name.split("/")
        if kind not in ("base","relation","token","kernel") or int(layer)!=meta["layer"] or not 1<=int(layer)<=64:
            raise ValueError("Invalid selected member identity")
        leaf=getattr(args,kind)/f"layer_{int(layer):02d}"
        done=js(leaf/"DONE.json")
        if done["domain"]!=args.domain or any(done.get(k)!=v for k,v in meta.items()):
            raise ValueError(f"VAL member receipt differs for {name}")
        if digest(leaf/"best.pt")!=meta["checkpoint_sha256"] or digest(leaf/"val.npz")!=meta["val_prediction_sha256"]:
            raise ValueError(f"Changed member before freeze: {name}")
        probabilities[name]=read_prob(leaf/"val.npz",val_rows)
    q,p=fused_scores(winner,probabilities)
    if (val["positions"]!=len(q) or abs(rank_auc(val_rows[1],q)-winner["step_AUROC"])>1e-10
            or abs(rank_auc(val_rows[2],p)-winner["prefix_AUROC"])>1e-10):
        raise ValueError("Chosen detector VAL ranks differ from its archived member scores and split")
    ref_layer=int(val["reference"].split("/")[1])
    base_leaf=args.base/f"layer_{ref_layer:02d}"
    base_done=js(base_leaf/"DONE.json")
    if (base_done["domain"]!=args.domain or base_done["layer"]!=ref_layer or
            digest(base_leaf/"val.npz")!=base_done["val_prediction_sha256"]):
        raise ValueError("Original VAL control changed")
    bp=read_prob(base_leaf/"val.npz",val_rows)
    gains=np.array([winner["step_AUROC"]-rank_auc(val_rows[1],bp[:,0]),
                    winner["prefix_AUROC"]-rank_auc(val_rows[2],bp[:,:2].sum(1))])
    if abs(gains.min()-winner["min_gain"])>1e-10 or abs(gains.mean()-winner["mean_gain"])>1e-10:
        raise ValueError("Selected VAL advantage differs from the archived original detector")
    out=args.out/"FROZEN.json"
    if out.exists():
        if js(out)!=frozen:
            raise ValueError("An incompatible detector was already frozen")
    else:
        write(out,frozen)


def assert_rows(z,ref):
    if not all(np.array_equal(z[k],a) for k,a in zip(("position_id","y","c"),ref[:3])):
        raise ValueError("Saved positions or labels differ from the frozen manifest")


def read_prob(path,ref):
    with np.load(path,allow_pickle=False) as z:
        assert_rows(z,ref)
        p=z["probability"].astype(np.float64,copy=False)
    if (p.shape!=(len(ref[0]),3) or not np.isfinite(p).all() or p.min()<-2e-6 or p.max()>1+2e-6
            or not np.allclose(p.sum(1),1.,atol=2e-6,rtol=0)):
        raise ValueError("Incomplete or invalid saved three-state distribution")
    return p


def retrieve_previous(bank,meta,ref,domain,split_sha):
    # Read an already evaluated component only after the complete new detector was frozen.
    mark=bank/"TEST_COMPLETE.json"
    archive=bank/"test.npz"
    if not mark.is_file():
        parent_freeze=bank/"FROZEN.json"
        if ((archive.exists() or (bank/"TEST_STARTED.json").exists()) and parent_freeze.is_file()
                and js(parent_freeze).get("checkpoint_sha256")==meta["checkpoint_sha256"]):
            raise RuntimeError("Original evaluation started without its complete receipt; replay is disabled")
        return None
    d=js(mark)
    if d.get("selection",{}).get("checkpoint_sha256")!=meta["checkpoint_sha256"]:
        return None
    acceptance=js(bank/"INDEPENDENT_ACCEPTANCE.json")
    if (acceptance["status"]!="INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED" or acceptance["domain"]!=domain
            or acceptance["split_sha256"]!=split_sha or acceptance["prediction_sha256"]!=d["prediction_sha256"]
            or acceptance["selection"]["checkpoint_sha256"]!=meta["checkpoint_sha256"]
            or acceptance["selection"]["layer"]!=meta["layer"] or not acceptance["checks"]["ids_labels_coverage"]
            or digest(archive)!=d["prediction_sha256"]):
        raise ValueError("Original TEST artifact hash differs")
    return read_prob(archive,ref)


def parent_equivalence(kind,pt,meta,base):
    """Prove the selected residual is exactly the original function for finite inputs."""
    import torch
    if kind not in ("token","relation") or meta["epoch"]!=0:
        return None
    parent=base/pt.parent.name
    pd=js(parent/"DONE.json")
    cd=js(pt.parent/"DONE.json")
    if (pd["domain"]!=cd["domain"] or pd["layer"]!=meta["layer"]
            or digest(parent/"best.pt")!=pd["checkpoint_sha256"]
            or cd["epoch"]!=0 or cd["checkpoint_sha256"]!=meta["checkpoint_sha256"]
            or cd["val_prediction_sha256"]!=pd["val_prediction_sha256"]):
        raise ValueError("Inconsistent epoch-zero lineage")
    if ((kind=="token" and cd["pins"]["parent"]!=pd["checkpoint_sha256"])
            or (kind=="relation" and cd["warm_start_done_sha256"]!=digest(parent/"DONE.json"))):
        raise ValueError("Epoch-zero fit does not pin this original layer")
    weights=torch.load(pt,map_location="cpu",weights_only=True)
    original=torch.load(parent/"best.pt",map_location="cpu",weights_only=True)
    base_keys={f"{h}.{p}" for h in ("step","recovery","reentry") for p in ("weight","bias")}
    if set(original)!=base_keys or not all(torch.equal(weights[k],original[k]) for k in base_keys):
        raise ValueError("Original linear maps changed in epoch-zero checkpoint")
    zeros=(("step_tokens.read.weight","prefix_tokens.read.weight","endpoint.weight") if kind=="token"
           else ("step_relation.readout.weight","prefix_relation.readout.weight"))
    if any(torch.count_nonzero(weights[k]).item() for k in zeros) or any(not x.isfinite().all() for x in weights.values()):
        raise ValueError("Residual output or endpoint is nonzero or nonfinite")
    return pd


def unreceipted(path, marker, pt_hash, freeze_hash, ref):
    """Recover the exact atomic output of this already-started invocation."""
    started=js(marker)
    if started.get("checkpoint")!=pt_hash or started.get("frozen_sha256")!=freeze_hash:
        raise ValueError("Orphan component lacks a matching frozen-model marker")
    if not path.exists():
        raise RuntimeError("Frozen component started without a complete saved prediction; replay is disabled")
    return read_prob(path,ref)


def run(args):
    import torch
    sys.path.insert(0,str(args.reference.resolve()))
    old=importlib.import_module("worker")
    if digest(old.HERE/"SPLIT.json")!=digest(args.split):
        raise ValueError("Worker reads a different split manifest")
    old.m.setup()
    frozen=js(args.out/"FROZEN.json")
    ref=rows_and_history(js(args.split),args.domain)
    if frozen["domain"]!=args.domain or frozen["split_sha256"]!=digest(args.split):
        raise ValueError("Frozen identity mismatch")
    checkpoint=frozen["members"]
    freeze_hash=digest(args.out/"FROZEN.json")
    predictions={}
    components={}
    equivalent={}
    output=args.out/"test.npz"
    if (args.out/"TEST_COMPLETE.json").exists():
        if digest(output)!=js(args.out/"TEST_COMPLETE.json")["prediction_sha256"]:
            raise ValueError("Damaged saved TEST result")
        return
    for name,meta in sorted(checkpoint.items()):
        kind,num=name.split("/")
        key=f"{kind}_{int(num):02d}"
        folder=args.out/"components"
        folder.mkdir(exist_ok=True)
        archived=folder/f"{key}.npz"
        receipt=folder/f"{key}.json"
        marker=folder/f"{key}.started"
        bank=getattr(args,kind)
        pt=bank/f"layer_{int(num):02d}"/"best.pt"
        if digest(pt)!=meta["checkpoint_sha256"]:
            raise ValueError("Frozen model hash differs")
        parent_meta=parent_equivalence(kind,pt,meta,args.base)
        identity=(int(num),(parent_meta or meta)["checkpoint_sha256"])
        proof={} if parent_meta is None else {"equivalent_parent_sha256":parent_meta["checkpoint_sha256"]}
        if receipt.exists():
            info=js(receipt)
            if (info["model_sha256"]!=digest(pt) or info["prediction_sha256"]!=digest(archived)
                    or any(info.get(k)!=v for k,v in proof.items())):
                raise ValueError("Component checkpoint or score hash differs")
            p=read_prob(archived,ref)
        else:
            already_saved=archived.exists()
            if marker.exists():
                p=unreceipted(archived,marker,meta["checkpoint_sha256"],freeze_hash,ref)
                source="one_frozen_component_forward"
            elif identity in equivalent:
                p=equivalent[identity]
                source="verified_equivalent_component"
            else:
                p=retrieve_previous(args.base if parent_meta else bank,parent_meta or meta,ref,
                                    args.domain,frozen["split_sha256"])
                source="verified_equivalent_parent_scores" if parent_meta else "verified_archived_scores"
            if p is None:
                if already_saved:
                    raise RuntimeError("Orphan prediction without matching source or execution marker")
                if kind=="base":
                    model_cls=old.StateModel
                elif kind=="relation":
                    model_cls=importlib.import_module("relation_model").StateModel
                elif kind in ("token","kernel"):
                    model_cls=importlib.import_module(kind+"_model").StateModel
                else:
                    raise ValueError(f"Unknown component family {kind}")
                net=model_cls(5120).cuda()
                net.load_state_dict(torch.load(pt,map_location="cpu",weights_only=True))
                if kind in ("token","kernel"):
                    parent=args.base/f"layer_{int(num):02d}"/"best.pt"
                    if digest(parent)!=js(pt.parent/"DONE.json")["pins"]["parent"]:
                        raise ValueError("Token projection checkpoint differs")
                    token_inputs=importlib.import_module("sampled_tokens").TokenInputs
                    data=token_inputs(args.domain,int(num),["test"],parent,device="cuda",
                                      cache_dir=args.cache,allow_frozen_test=True)
                else:
                    data=old.Inputs(args.domain,int(num),["test"])
                target=data.data["test"]
                if not all(np.array_equal(a,b) for a,b in zip((target.keys,target.y,target.c),ref[:3])):
                    raise ValueError("Feature loader changed TEST ordering")
                with marker.open("x") as f:
                    f.write(json.dumps({"time":time.time(),"checkpoint":meta["checkpoint_sha256"],"frozen_sha256":freeze_hash}))
                p,_=old.predict(net,data,"test")
                source="one_frozen_component_forward"
                del data,net,target
                torch.cuda.empty_cache()
            if already_saved:
                recovered=read_prob(archived,ref)
                if not np.array_equal(recovered,p):
                    raise ValueError("Unreceipted prediction differs from verified source")
            else:
                save(archived,position_id=ref[0],y=ref[1],c=ref[2],probability=p)
            info={"source":source,"model_sha256":digest(pt),"prediction_sha256":digest(archived),**proof}
            write(receipt,info)
        if (p.shape!=(len(ref[0]),3) or not np.isfinite(p).all() or p.min() < -2e-6 or
                p.max()>1+2e-6 or not np.allclose(p.sum(axis=1),1.,rtol=0,atol=2e-6)):
            raise ValueError("Invalid member probabilities")
        predictions[name]=p
        equivalent[identity]=p
        components[name]=info
    q,p=fused_scores(frozen["selection"],predictions)
    save(output,position_id=ref[0],y=ref[1],c=ref[2],step=q,prefix=p)
    write(args.out/"TEST_COMPLETE.json",dict(domain=args.domain,prediction_sha256=digest(output),
          frozen_sha256=digest(args.out/"FROZEN.json"),components=components))


def audit(args):
    frozen=js(args.out/"FROZEN.json")
    end=js(args.out/"TEST_COMPLETE.json")
    if (frozen["domain"]!=args.domain or end["domain"]!=args.domain or frozen["split_sha256"]!=digest(args.split)
            or end["frozen_sha256"]!=digest(args.out/"FROZEN.json") or end["prediction_sha256"]!=digest(args.out/"test.npz")):
        raise ValueError("Result provenance mismatch")
    ref=rows_and_history(js(args.split),args.domain)
    sources={}
    for name,meta in frozen["members"].items():
        kind,layer=name.split("/")
        leaf=args.out/"components"/f"{kind}_{int(layer):02d}.npz"
        saved=end["components"][name]
        if digest(leaf)!=saved["prediction_sha256"] or saved["model_sha256"]!=meta["checkpoint_sha256"]:
            raise ValueError("Saved component does not match its freeze")
        with np.load(leaf,allow_pickle=False) as member:
            assert_rows(member,ref)
            sources[name]=member["probability"].astype(np.float64)
    recipe=frozen["selection"]
    def average(names):
        return np.stack([sources[n] for n in names]).mean(axis=0)
    def inherit(a):
        d=a[:,1]+a[:,2]
        return np.divide(a[:,1],d,where=d>0,out=np.zeros_like(d))
    if "token_blend" in recipe:
        blend=recipe["token_blend"]
        a=sources[blend["member"]]
        w,v=blend["step_weight"],blend["inherited_weight"]
        expected_q=a[:,0].copy()*w
        expected_k=inherit(a)*v
        if w<1:
            expected_q+=(1-w)*average(blend["pooled_step"])[:,0]
        if v<1:
            expected_k+=(1-v)*inherit(average(blend["pooled_inherited"]))
    else:
        expected_q=average(recipe["step_members"])[:,0]
        expected_k=inherit(average(recipe["prefix_members"]))
    expected_p=expected_q+(1-expected_q)*expected_k
    with np.load(args.out/"test.npz",allow_pickle=False) as z:
        assert_rows(z,ref)
        q,p=z["step"],z["prefix"]
        if (not np.isfinite(q).all() or not np.isfinite(p).all() or (q<0).any()
                or (p>1+2e-6).any() or (q>p+2e-6).any()):
            raise ValueError("Invalid saved marginals")
        if (not np.allclose(expected_q,q,atol=1e-7,rtol=0) or
                not np.allclose(expected_p,p,atol=2e-6,rtol=0)):
            raise ValueError("Independent combination differs from saved scores")
        metrics={key:measure(labels,score,ref[3]) for key,labels,score in (("step",ref[1],q),("prefix",ref[2],p))}
    write(args.out/"INDEPENDENT_ACCEPTANCE.json",dict(domain=args.domain,configuration=frozen["configuration"],
          status="INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED",metrics=metrics,positions=len(ref[0]),
          selected=frozen["selection"],selection_sha256=end["frozen_sha256"],prediction_sha256=end["prediction_sha256"],
          manifest_sha256=frozen["split_sha256"],components=end["components"],additional_model_replays=0,
          checks=dict(rank_sum_AUROC=True,decomposition=True,position_id_labels_coverage=True,finite_ordered_marginals=True)))


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","score","audit"])
    for field in ("base","relation","token","kernel","cache","val","reference","out","split"):
        parser.add_argument("--"+field,type=Path,required=field in ("out","split"))
    parser.add_argument("--domain",required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".final.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        {"freeze":freeze,"score":run,"audit":audit}[args.action](args)

if __name__=="__main__":
    main()
