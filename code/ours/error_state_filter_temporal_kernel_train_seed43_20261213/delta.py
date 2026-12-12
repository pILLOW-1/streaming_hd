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
    for seed in [4317,4318,4319]:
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
    sample=x[pick(folds[0])]

    std,mu=torch.std_mean(sample,0);scale=std.median().item()
    del sample
    z=((x-mu)/std.clamp_min(1e-5)).clamp(-4,4)
    def feat(v):
        # A Cholesky solve computes all one-step innovations, each row only uses its prefix.
        gram=v@v.T/v.shape[1]
        t=torch.arange(len(v),device=v.device)
        gram*=torch.exp(-(t[:,None]-t[None,:]).abs().float()/8)
        left=torch.linalg.cholesky(gram+.25*torch.eye(len(v),device=v.device))
        result=torch.linalg.solve_triangular(left,v,upper=False)*left.diag()[:,None]
        result[0]=0
        return result
    torch.backends.cuda.matmul.allow_tf32=False
    rel=torch.cat([feat(v) for v in z.split(lens.tolist())])
    assert torch.isfinite(rel).all()
    v=z.split(lens.tolist())[int(lens.argmax())][:15]
    chk=feat(v)
    for i in range(1,len(v)):
        past=v[:i]
        t=torch.arange(i+1,device=v.device)
        g=(v[:i+1]@v[:i+1].T/v.shape[1])*torch.exp(-(t[:,None]-t[None,:]).abs().float()/8)
        target=v[i]-g[i,:i]@torch.linalg.solve(g[:i,:i]+.25*torch.eye(i,device=v.device),past)
        torch.testing.assert_close(chk[i],target,atol=2e-4,rtol=2e-4)
    surprise=torch.empty_like(rel)
    for aa,bb,cc in zip(surprise.split(1024),rel.split(1024),z.split(1024)):aa.copy_((bb.abs()-cc.abs())*scale)
    surprise[np.cumsum([0]+lens.tolist()[:-1])]=0
    rel*=scale
    del z
    torch.backends.cuda.matmul.allow_tf32=True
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
    # Weights affect optimization only, with unit mean across fit positions.
    weight=np.clip(np.sqrt(np.median(lens[folds[0]])/lens),.25,2.)
    weight/=np.average(weight[folds[0]],weights=lens[folds[0]])
    wt=torch.tensor(np.repeat(weight,lens),dtype=x.dtype,device=x.device)
    def inputs(name,j):
        return x[j] if name in ('base','balanced') else torch.cat([x[j],surprise[j]],1)
    models={'base':StateModel(5120).cuda(),'balanced':StateModel(5120).cuda(),'recent':StateModel(10240).cuda(),'both':StateModel(10240).cuda()}
    models['balanced'].load_state_dict(models['base'].state_dict())
    with torch.no_grad():
      for name in ('recent','both'):
        for a1,a2 in zip(models['base'].parameters(),models[name].parameters()):
            if a2.ndim==2:a2.zero_();a2[:,:5120].copy_(a1)
            else:a2.copy_(a1)
    j=pick(folds[0][:2])
    pr=[mm.forward_batch(inputs(k,j),lens[folds[0][:2]]) for k,mm in models.items()]
    for v in pr[1:]:torch.testing.assert_close(pr[0],v,atol=1e-4,rtol=1e-4)
    opt={k:torch.optim.Adam(v.parameters(),lr=.001,weight_decay=.01) for k,v in models.items()}
    rng=np.random.default_rng(42)
    best={k:-1 for k in models};epochs={}
    for ep in range(1,21):
        for ii in batches(lens,rng.permutation(folds[0])):
            j=pick(ii)
            for k,mm in models.items():
                opt[k].zero_grad(set_to_none=True)
                pr=mm.forward_batch(inputs(k,j),lens[ii])
                if k in ('balanced','both'):
                    item=torch.nn.functional.binary_cross_entropy(pr,torch.stack([y[j],c[j]],1),reduction='none').sum(1)
                    loss=(wt[j]*item).mean()
                else:loss=marginal_bce(pr,y[j],c[j])
                loss.backward();opt[k].step()
        dev=ev(models,folds[1])
        for k,metrics in dev.items():
            score=metrics[0][0]+metrics[1][0]
            if score>best[k]:
                best[k]=score;epochs[k]=ep
                torch.save(models[k].state_dict(),R/(d+str(seed)+k+'.pt'))
        if ep%5==0:print(d,seed,ep,best,flush=True)
    for k,mm in models.items():mm.load_state_dict(torch.load(R/(d+str(seed)+k+'.pt'),weights_only=True))
    results=ev(models,folds[2])
    out=dict(verified=True,domain=d,layer=layers[d],epochs=epochs,scale=scale,families=list(map(len,group)),positions=[int(lens[g].sum()) for g in folds],metrics=results)
    return out
from sklearn.metrics import roc_auc_score
fit(sys.argv[1])
