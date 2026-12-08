"""Fit a frozen-parent token residual on the original joint-VAL reference layer only."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from fit_relation import copy_atomic, validate_digests
from select_gain import digest, rank

ARM="ErrorStateFilterTokenSourceResidual"


def fit(args, ref, token_inputs, state_cls, loss_fn, torch):
    base=args.bank/f"layer_{args.layer:02d}"
    previous=ref.m.rd(base/"DONE.json")
    validate_digests(base,previous)
    all_layers=[ref.m.rd(args.bank/f"layer_{i:02d}"/"DONE.json") for i in range(1,65)]
    if (any(r["domain"]!=args.domain or r["layer"]!=i for i,r in enumerate(all_layers,1))
            or max(all_layers,key=lambda r:rank(r["metrics"]))!=previous):
        raise ValueError("Token arm must use the original joint-VAL reference layer")
    leaf=args.output/base.name
    leaf.mkdir(parents=True,exist_ok=True)
    lock=(leaf/".lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train_one(args,ref,token_inputs,state_cls,loss_fn,torch,base,previous,leaf)
    finally:
        lock.close()


def train_one(args, ref, token_inputs, state_cls, loss_fn, torch, base, previous, leaf):
    code=Path(__file__).resolve().parent
    pins={n:digest(code/n) for n in ("fit_token.py","token_model.py","sampled_tokens.py")}
    pins["parent"]=digest(base/"best.pt")
    pins["parent_VAL"]=digest(base/"val.npz")
    pins["split"]=digest(args.reference/"SPLIT.json")
    if (leaf/"DONE.json").exists():
        done=ref.m.rd(leaf/"DONE.json")
        if done.get("pins")!=pins or done["domain"]!=args.domain or done["arm"]!=ARM:
            raise ValueError("Token checkpoint identity changed")
        validate_digests(leaf,done)
        return
    ref.m.setup()
    inputs=token_inputs(args.domain,args.layer,["train","val"],base/"best.pt",device="cuda",cache_dir=args.cache)
    train,val=inputs.data["train"],inputs.data["val"]
    if not set(train.group).isdisjoint(val.group):
        raise ValueError("TRAIN and VAL overlap")
    ref.write(leaf/"INPUT_PINS.json",dict(files=pins,sources=inputs.proof))
    net=state_cls(5120).cuda()
    net.load_parent(torch.load(base/"best.pt",map_location="cpu",weights_only=True))
    for module in (net.step,net.recovery,net.reentry):
        module.requires_grad_(False)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(42)
    state_file=leaf/"resume.pt"
    epoch,cursor,slot,order=1,0,0,None
    count,total=0,0.
    mask=ref.correction_positions(val.records)
    def weights(path):
        ref.m.atomic_torch(path,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    def snapshot():
        ref.m.atomic_torch(state_file,dict(epoch=epoch,cursor=cursor,order=order,slot=slot,best=best,
              count=count,total=total,model=net.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,
              torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),pins=pins))
    if state_file.exists():
        state=torch.load(state_file,map_location="cpu",weights_only=False)
        if state["pins"]!=pins:
            raise ValueError("Token resume pins differ")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch,cursor,slot,order,best,count,total=(state[k] for k in ("epoch","cursor","slot","order","best","count","total"))
        rng.bit_generator.state=state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        with np.load(base/"val.npz",allow_pickle=False) as z:
            if not all(np.array_equal(a,z[k]) for k,a in (("position_id",val.keys),("y",val.y),("c",val.c))):
                raise ValueError("Token VAL positions differ from the reference")
            stats=ref.m.a2.val_stats(val,z["probability"])
            correction=ref.val_correction_rho(z["rho"],val.c,mask)
        if any(abs(stats[k]-previous["metrics"][k])>1e-7 for k in ("mean_AUROC","step_AUROC","prefix_AUROC")):
            raise ValueError("Token warm-start scores disagree")
        best=dict(epoch=0,metrics=stats,val_correction_rho=correction)
        weights(leaf/"best.0.pt")
        copy_atomic(base/"val.npz",leaf/"val.0.npz")
        snapshot()
    sy=torch.as_tensor(train.y,device="cuda",dtype=torch.float32)
    py=torch.as_tensor(train.c,device="cuda",dtype=torch.float32)
    offsets=np.r_[0,np.cumsum([len(r["retained_original_step_ids"]) for r in train.records])]
    last=time.time()
    while epoch<=100 and epoch-1-best["epoch"]<10:
        if order is None:
            order=rng.permutation(len(train.records)).tolist()
        net.train()
        for ids,end in ref.batches(train.records,order,cursor):
            if time.time()>=args.deadline:
                snapshot()
                raise SystemExit(75)
            ix=torch.as_tensor(np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in ids]),device="cuda")
            opt.zero_grad(set_to_none=True)
            scores=ref.scores(net,inputs.rows["train"],ids)
            loss=loss_fn(scores[:,:2],sy[ix],py[ix])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite TRAIN loss")
            loss.backward()
            opt.step()
            count+=len(ix)
            total+=float(loss.detach())*len(ix)
            cursor=end
            if time.time()-last>45:
                snapshot()
                last=time.time()
        if count!=len(sy):
            raise ValueError("Missing retained TRAIN rows")
        p,rho=ref.predict(net,inputs,"val")
        stats=ref.m.a2.val_stats(val,p)
        if not all(np.isfinite(rank(stats))):
            raise FloatingPointError("Nonfinite validation metric")
        if rank(stats)>rank(best["metrics"]):
            slot=1-slot
            weights(leaf/f"best.{slot}.pt")
            ref.snap(leaf/f"val.{slot}.npz",probability=p,rho=rho,position_id=val.keys,y=val.y,c=val.c)
            best=dict(epoch=epoch,metrics=stats,val_correction_rho=ref.val_correction_rho(rho,val.c,mask))
        ref.write(leaf/"PROGRESS.json",dict(epoch=epoch,best_epoch=best["epoch"],train_loss=total/count,metrics=stats))
        epoch,cursor,order,count,total=epoch+1,0,None,0,0.
        snapshot()
    copy_atomic(leaf/f"best.{slot}.pt",leaf/"best.pt")
    copy_atomic(leaf/f"val.{slot}.npz",leaf/"val.npz")
    ref.write(leaf/"DONE.json",dict(best,domain=args.domain,layer=args.layer,arm=ARM,pins=pins,
          trained_epochs=epoch-1,checkpoint_sha256=digest(leaf/"best.pt"),val_prediction_sha256=digest(leaf/"val.npz")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--domain",required=True)
    parser.add_argument("--layer",required=True,type=int)
    parser.add_argument("--deadline",required=True,type=float)
    for field in ("reference","bank","output","cache"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    if not np.isfinite(args.deadline) or time.time()>=args.deadline:
        raise SystemExit(75)
    sys.path.insert(0,str(args.reference.resolve()))
    import torch
    import worker
    from sampled_tokens import TokenInputs
    from token_model import StateModel
    from state_model import marginal_bce
    fit(args,worker,TokenInputs,StateModel,marginal_bce,torch)

if __name__=="__main__":
    main()
