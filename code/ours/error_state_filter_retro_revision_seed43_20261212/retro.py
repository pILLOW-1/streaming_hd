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
def gate():
    assert native_kernel() is not None
    x=torch.randn(10,3,dtype=torch.float64,requires_grad=True)
    u,v=_NativeFilter.apply(x,[1,6,3]),torch_filter(x,[1,6,3])
    torch.testing.assert_close(u,v)
    torch.testing.assert_close(*[torch.autograd.grad(t.sum(),x)[0] for t in [u,v]])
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
def load(d):
    from feature_inputs import Inputs,m
    a=Inputs(d,layers[d],['train','val'])
    ret=[]
    for k in ['train','val']:
        z=a.data[k]
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.cat(a.rows[k])
        assert sum(lens)==len(x)==len(z.y)
        keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
        assert np.array_equal(keys,z.keys)
        prior=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
        ret.append((x,lens,np.asarray(z.y,dtype=bool),np.asarray(z.c,dtype=bool),prior,keys))
    return ret
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from worker import init,R
def shift(x,lens):
    a=np.roll(x,1)
    start=np.cumsum([0]+lens[:-1])
    a[start]=0
    return a
def labels(part):
    _,lens,y,c,_,keys=part
    assert len(set(keys))==len(y) and not (y&~c).any()
    old=shift(c,lens)
    return np.column_stack([old,y,c]).astype('int64')
def output(z,arm,lens):
    if arm==1:return z[:,0].sigmoid(),None,None,None
    a=z.softmax(1)
    if arm==2:return a[:,2:].sum(1),None,a[:,1]+a[:,3],(z[:,2]-z[:,3]).sigmoid()
    # 000 001 011 100 101 111
    back=a[:,3:].sum(1)
    q=a[:,2]+a[:,5]
    rho=z[:,3]-z[:,4]
    if arm==3:return back,q,q+a[:,1]+a[:,4],rho.sigmoid()
    eta=z[:,1]-z[:,0]
    logq=torch.logsumexp(z[:,[2,5]],1)-torch.logsumexp(z[:,[0,1,3,4]],1)
    pred=_NativeFilter.apply(torch.stack([logq,rho,eta],1),lens)
    return back,pred[:,0],pred[:,1],pred[:,2]
def objective(z,t,arm,lens):
    b,y,c=t.T
    if arm==1:return F.binary_cross_entropy_with_logits(z[:,0],b.float())
    if arm==2:return F.cross_entropy(z,2*b+c)
    loss=F.cross_entropy(z,3*b+y+c)
    if arm==4:
        _,q,p,_=output(z,arm,lens)
        loss=loss+F.binary_cross_entropy(q,y.float())+F.binary_cross_entropy(p,c.float())
    return loss
def check():
    gate()
    z=torch.randn(6,6,dtype=torch.double,requires_grad=True)
    t=torch.tensor([[0,0,0],[0,0,1],[0,1,1],[1,0,0],[1,0,1],[1,1,1]])
    assert (t@torch.tensor([3,1,1])).tolist()==list(range(6))
    a=z.softmax(1)@t.double()
    b,q,p,_=output(z,3,[2,4])
    torch.testing.assert_close(torch.stack([b,q,p],1),a)
    b,q,p,r=output(z,4,[2,4])
    torch.testing.assert_close(p[[0,2]],q[[0,2]])
    torch.testing.assert_close(q,a[:,1])
    assert torch.isfinite(torch.autograd.grad(p.sum(),z)[0]).all()
    print('PASS labels, marginals, resets, filter outputs and gradients',flush=True)
def diagnostics(pred,part):
    _,lens,y,c,h,keys=part
    b,q,p,r=pred
    old=shift(c,lens)
    nofirst=np.ones(len(y),bool)
    nofirst[np.cumsum([0]+lens[:-1])]=False
    U=old&~y
    def score(x,target,mask):
        return float(100*roc_auc_score(target[mask],x[mask]))
    out={}
    if b is not None:
        out['back']=score(b,old,nofirst)
        out['back_clean_now']=score(b,old,nofirst&~c)
    if r is not None:out['correction']=score(r,~c,U)
    if q is not None:
        out['step']=auc(q,y,h)
        recent=shift(y,lens)
        out['step_recent']=score(q,y,y|recent)
    if p is not None:
        out['prefix']=auc(p,c,h)
        out['active_recovered']=score(p,c,h&~y)
        out['lag']=score(shift(p,lens),old,nofirst)
        # Compare active against recovered at the same number of earlier positive Prefix steps.
        counts=np.concatenate([np.r_[0,w.cumsum()[:-1]] for w in np.split(c,np.cumsum(lens)[:-1])])
        assert np.array_equal(h,counts>0)
        mask=h&~y
        idx=np.flatnonzero(mask)
        ii=idx[np.argsort(counts[idx])]
        numerator=denom=0
        for g in np.split(ii,np.where(np.diff(counts[ii]))[0]+1):
            pos=np.sort(p[g][c[g]])
            neg=p[g][~c[g]]
            if len(pos)*len(neg):
                numerator+=(len(pos)-.5*(pos.searchsorted(neg,'left')+pos.searchsorted(neg,'right'))).sum()
                denom+=len(pos)*len(neg)
        out['matched_state']=float(100*numerator/denom)
        out['matched_pairs']=int(denom)
    return out
def reference(dom,part):
    f=R.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/dom/'CurrentStepFilterWD1e2'
    meta=json.loads((f/'FROZEN.json').read_text())
    path=f/('layer_%02d'%layers[dom])/'val.npz'
    assert meta['layer']==layers[dom] and hashlib.sha256(path.read_bytes()).hexdigest()==meta['val_prediction_sha256']
    _,lens,y,c,h,keys=part
    with np.load(path,allow_pickle=False) as ar:
        assert all(np.array_equal(ar[k],v) for k,v in [('position_id',keys),('y',y),('c',c)])
        q,u,_=ar['probability'].astype(float).T
        p=q+u
        return diagnostics((shift(p,lens),q,p,ar['rho'] if 'rho' in ar else None),part)
def fit(d,arm,parts):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    x,lens,y,c,h,_=parts[0]
    v,vl,vy,vc,vh,keys=parts[1]
    old=shift(vc,vl)
    use=np.ones(len(vy),bool)
    use[np.cumsum([0]+vl[:-1])]=False
    tx=x.split(lens)
    target=torch.as_tensor(labels(parts[0]),device=x.device).split(lens)
    model=torch.nn.Linear(5120,[0,1,4,6,6][arm]).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    root=R/(d+'E'+str(arm))
    best=None
    start=1
    def save(path,obj):
        tmp=path.with_suffix('.pending')
        torch.save(obj,tmp)
        tmp.replace(path)
    if root.with_suffix('.pt').exists():
        r=torch.load(root.with_suffix('.pt'),weights_only=False)
        model.load_state_dict(r['net'])
        opt.load_state_dict(r['opt'])
        rng.bit_generator.state=r['rng']
        best=r['best']
        start=r['epoch']+1
    ep=start-1
    while ep<100 and (best is None or ep-best['epoch']<10):
        ep+=1
        for ids in batches(lens,rng.permutation(len(lens))):
            pack=lambda a:torch.cat([a[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            loss=objective(model(pack(tx)),pack(target),arm,[lens[i] for i in ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=tuple(a.detach().double().cpu().numpy() if a is not None else None for a in output(model(v),arm,vl))
            b,q,p,r=pred
            assert all(np.isfinite(a).all() for a in pred if a is not None)
            if q is not None: assert (q<=p+1e-6).all()
            pairs=[(b[use],old[use])] if arm==1 else [(p,vc)] if arm==2 else [(q,vy),(p,vc)]
            rank=tuple(float(np.mean(vals)) for vals in zip(*[(auc(x,t,vh)[0] if arm!=1 else roc_auc_score(t,x)*100,ap(x,t),np.log(np.where(t,x,1-x).clip(1e-10,1)).mean()) for x,t in pairs]))
            if best is None or rank>best['rank']:
                best=dict(rank=rank,epoch=ep)
                save(root.with_suffix('.best.pt'),dict(net=model.state_dict(),best=best,pred=pred,keys=keys,y=vy,c=vc))
            save(root.with_suffix('.pt'),dict(net=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,best=best,epoch=ep,torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
    obj=torch.load(root.with_suffix('.best.pt'),map_location='cpu',weights_only=False)
    assert obj['best']==best and np.array_equal(obj['keys'],keys) and np.array_equal(obj['y'],vy) and np.array_equal(obj['c'],vc)
    pred=obj['pred']
    metrics=diagnostics(pred,parts[1])
    for task,sc,t in [('step',pred[1],vy),('prefix',pred[2],vc)]:
        if sc is not None:
            for j,mask in enumerate([np.ones_like(t),t|~vh,t|vh]):
                assert abs(100*roc_auc_score(t[mask],sc[mask])-metrics[task][j])<1e-7
    print(d,arm,ep,best['epoch'],metrics,flush=True)
    return dict(epoch=best['epoch'],epochs=ep,**metrics)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    check()
    d=sys.argv[1]
    a=load(d)
    assert not set(a[0][-1])&set(a[1][-1])
    result=dict(verified=False,layer=layers[d],train=len(a[0][1]),val=len(a[1][1]),val_positions=len(a[1][2]))
    for j in [0,1,2,3,4]:
        result['E'+str(j)]=reference(d,a[1]) if j==0 else fit(d,j,a)
        (R/(d+'.partial')).write_text(json.dumps(result,allow_nan=False))
    result['verified']=True
    (R/(d+'.json')).write_text(json.dumps(result,allow_nan=False))
    print('VERIFIED',d,flush=True)
