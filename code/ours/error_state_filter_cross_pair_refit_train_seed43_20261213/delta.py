import os,sys,json,hashlib,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import numpy as np
import torch
from state_model import StateModel,native_kernel,marginal_bce,torch_filter,_NativeFilter
def auc(x,y,h):
    a=np.sort(x[y]);v=x[~y]
    z=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    return [float(k*100) for k in (z.mean(),z[~h[~y]].mean(),z[h[~y]].mean())]

layers={'Math':47,'Science':47,'Logic':48,'Multi-hop':48,'Factuality':47}
def ap(x,y):
    idx=(-x).argsort(kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(x[idx])),len(x)-1]
    hits=y[idx].cumsum()[ends]
    return float((np.diff(np.r_[0,hits])*hits/(ends+1)).sum()/hits[-1])
def batches(lengths,order):
    group=[];n=0
    for i in order:
        group.append(i);n+=lengths[i]
        if n>=256:yield group;group=[];n=0
    if group:yield group
from torch import nn
from worker import init,R,Inputs,m,HERE
def pair(score,pos,neg,tid,n):
    # Exact mean of (0.5 - positive + negative)^2 over distinct trajectories.
    def moments(mask):
        w=mask.to(torch.float64)
        v=score.double()*w
        return [torch.zeros(n,device=v.device,dtype=v.dtype).scatter_add(0,tid,k) for k in (w,v,v*v)]
    p,a,b=moments(pos)
    r,c,e=moments(neg)
    r,c,e=[u.sum()-u for u in (r,c,e)]
    den=(p*r).sum()
    return ((.25*p-a+b)*r+(p-2*a)*c+p*e).sum()/den.clamp_min(1)
def validate_pair(device):
    x=torch.tensor([.4,.55,.9,.3,.2,.1],device=device,dtype=torch.double,requires_grad=True)
    tid=torch.tensor([0,0,0,1,1,2],device=device)
    pos=torch.tensor([1,0,1,0,1,0],device=device).bool()
    v=pair(x,pos,~pos,tid,3)
    mask=pos[:,None]&(~pos[None,:])&(tid[:,None]!=tid[None,:])
    w=((.5-x[:,None]+x[None,:])[mask]**2).mean()
    torch.testing.assert_close(v,w)
    torch.testing.assert_close(torch.autograd.grad(v,x)[0],torch.autograd.grad(w,x)[0])
    assert pair(x,pos,~pos,tid*0,3)==0
def fit(d):
    init()
    ds=Inputs(d,layers[d],['train'])
    a=ds.data['train']
    rows=a.records
    lens=np.array([len(r['retained_original_step_ids']) for r in rows])
    keys=[r['sample_id']+':'+str(j) for r in rows for j in r['retained_original_step_ids']]
    assert np.array_equal(keys,a.keys) and len(keys)==len(set(keys))
    x=torch.cat(ds.rows['train'])
    assert len(x)==sum(lens) and torch.isfinite(x).all()
    lookup={r['sample_id']:r['question_family_id'] for r in m.rd(HERE/'SPLIT.json')['domains'][d]['records'] if r['split']=='train'}
    family=[lookup[r['sample_id']] for r in rows]
    assert all(family)
    out={}
    for seed in [4320,4321,4322]:
        torch.manual_seed(42)
        out[seed]=trial(d,seed,x,a,lens,keys,family)
        (R/(d+'.partial.json')).write_text(json.dumps(out,allow_nan=False))
    (R/(d+'.json')).write_text(json.dumps(dict(verified=True,results=out),allow_nan=False))
    print('VERIFIED',d,flush=True)
def trial(d,seed,x,a,lens,keys,family):
    ids=np.random.default_rng(seed).permutation(sorted(set(family)))
    group=np.split(ids,[int(.6*len(ids)),int(.8*len(ids))])
    folds=[np.flatnonzero(np.isin(family,g)) for g in group]
    assert sum(map(len,folds))==len(family)
    ix=torch.arange(len(x),device=x.device).split(lens.tolist())
    def pick(idx):return torch.cat([ix[i] for i in idx])
    y,c=[torch.as_tensor(v,dtype=x.dtype,device=x.device) for v in [a.y,a.c]]
    validate_pair(x.device)
    scale=.5
    def ev(models,ii):
        j=pick(ii)
        ys,cs=[v[j].cpu().numpy().astype(bool) for v in [y,c]]
        ls=lens[ii].tolist()
        h=np.concatenate([np.maximum.accumulate(np.r_[False,g[:-1]]) for g in np.split(cs,np.cumsum(ls)[:-1])])
        old=np.roll(cs,1);old[np.cumsum([0]+ls[:-1])]=False
        risk=old&~ys
        out={}
        with torch.no_grad():
            for name,model in models.items():
                pr=model.forward_batch_events(inputs(name,j),ls)
                q,p,r,_=pr.cpu().numpy().T
                assert np.isfinite(q+p+r).all() and (q<=p+1e-6).all()
                out[name]=[auc(q,ys,h),auc(p,cs,h),float(100*roc_auc_score(~cs[risk],r[risk]))]
                if ii is folds[2]:
                    idx=j.cpu().numpy()
                    fn=R/(d+str(seed)+name+'.audit.npz')
                    np.savez(fn,position_id=np.asarray(keys)[idx],q=q,p=p,y=ys,c=cs)
                    with np.load(fn,allow_pickle=False) as aa:
                        assert np.array_equal(aa['position_id'],np.asarray(keys)[idx])
                        for ix,(field,label) in enumerate([('q','y'),('p','c')]):
                            truth=aa[label]
                            for msk,val in zip([np.ones_like(h),truth|~h,truth|h],out[name][ix]):
                                assert abs(100*roc_auc_score(truth[msk],aa[field][msk])-val)<1e-6
        return out
    def inputs(name,j):return x[j]
    models={'base':StateModel(5120).cuda()}
    opt={k:torch.optim.Adam(v.parameters(),lr=.001,weight_decay=.01) for k,v in models.items()}
    rng=np.random.default_rng(42)
    best={k:-1 for k in models};epochs={}
    for ep in range(1,21):
        for ii in batches(lens,rng.permutation(folds[0])):
            j=pick(ii)
            for k,mm in models.items():
                opt[k].zero_grad(set_to_none=True)
                pr=mm.forward_batch(inputs(k,j),lens[ii])
                loss=marginal_bce(pr,y[j],c[j])
                loss.backward();opt[k].step()
        dev=ev(models,folds[1])
        for k,metrics in dev.items():
            score=metrics[0][0]+metrics[1][0]
            if score>best[k]:
                best[k]=score;epochs[k]=ep
                torch.save(models[k].state_dict(),R/(d+str(seed)+k+'.pt'))
        if ep%5==0:print(d,seed,ep,best,flush=True)
    for k,mm in models.items():mm.load_state_dict(torch.load(R/(d+str(seed)+k+'.pt'),weights_only=True))
    import copy
    # Only fit labels define the ordered comparison sets, never inputs.
    ls=lens[folds[0]].tolist()
    j=pick(folds[0])
    xx=x[j]
    yy,cc=y[j],c[j]
    h=torch.cat([torch.cat([v.new_zeros(1),v[:-1]]).cummax(0).values for v in cc.split(ls)]).bool()
    tid=torch.tensor(np.repeat(np.arange(len(ls)),ls),device=x.device,dtype=torch.long)
    old=cc.bool()&~yy.bool()&h
    recovered=~cc.bool()&~yy.bool()&h
    assert old.any() and recovered.any()
    refit={k:copy.deepcopy(models['base']) for k in ('refit','oldpair','dualpair')}
    opts={k:torch.optim.Adam(v.parameters(),lr=.0001,weight_decay=.01) for k,v in refit.items()}
    for k in refit:
        best[k]=best['base'];epochs[k]=0
    for ep in range(1,13):
        for k,mm in refit.items():
            opts[k].zero_grad(set_to_none=True)
            pr=mm.forward_batch(xx,ls)
            loss=marginal_bce(pr,yy,cc)
            if k!='refit':loss=loss+.25*pair(pr[:,1],old,recovered,tid,len(ls))
            if k=='dualpair':loss=loss+.25*pair(pr[:,0],yy.bool(),h&~yy.bool(),tid,len(ls))
            assert torch.isfinite(loss)
            loss.backward();opts[k].step()
        for k,metrics in ev(refit,folds[1]).items():
            score=metrics[0][0]+metrics[1][0]
            if score>best[k]:
                best[k]=score;epochs[k]=ep
                torch.save(refit[k].state_dict(),R/(d+str(seed)+k+'.pt'))
    for k,mm in refit.items():
        if epochs[k]:mm.load_state_dict(torch.load(R/(d+str(seed)+k+'.pt'),weights_only=True))
        else:mm.load_state_dict(models['base'].state_dict())
        models[k]=mm
    print(d,seed,epochs,flush=True)
    results=ev(models,folds[2])
    out=dict(verified=True,domain=d,layer=layers[d],epochs=epochs,scale=scale,families=list(map(len,group)),positions=[int(lens[g].sum()) for g in folds],metrics=results)
    return out
from sklearn.metrics import roc_auc_score
fit(sys.argv[1])
