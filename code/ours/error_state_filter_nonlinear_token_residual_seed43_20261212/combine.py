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
def load(d,read_layer):
    from feature_inputs import Inputs,m
    a=Inputs(d,read_layer,['train','val'])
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
from torch import nn

def get_data(d):
    parts=load(d,layers[d])
    source=R.parent/'error_state_filter_anchored_profile_logic_fact_seed43_20261212'
    assert json.loads((source/(d+'.json')).read_text())['verified']
    pf=source/(d+'.profile.pt')
    assert hashlib.sha256((Path(__file__).parent/'SPLIT.json').read_bytes()).hexdigest()==hashlib.sha256((Path(__file__).parent.parent/source.name/'SPLIT.json').read_bytes()).hexdigest()
    feats=torch.load(pf,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in feats)
    print(d,'profile',hashlib.sha256(pf.read_bytes()).hexdigest(),flush=True)
    root=R.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2'/('layer_%02d'%layers[d])
    rec=json.loads((root/'DONE.json').read_text())
    assert hashlib.sha256((root/'best.pt').read_bytes()).hexdigest()==rec['checkpoint_sha256']
    model=StateModel(5120).cuda()
    model.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True))
    with torch.no_grad():
        x,ll=parts[0][:2]
        train=model.forward_batch_events(x,ll)[:,:2]
    ref=reference(d,parts[1])
    with np.load(root/'val.npz',allow_pickle=False) as f:
        q,u,_=f['probability'].astype(float).T
        val=torch.tensor(np.stack((q,q+u),1),dtype=x.dtype,device=x.device)
    out=[]
    for z,ft,pair in zip(parts,feats,[train,val]):
        assert ft.shape==(len(pair),79) and torch.isfinite(ft).all()
        q,p=pair.unbind(1)
        k=((p-q)/(1-q).clamp_min(1e-7)).clamp(0,1)
        inp=torch.cat([torch.logit(torch.stack([q,k],1),eps=1.e-6),ft.cuda()],1)
        out.append((inp,*z[1:]))
    return out,ref

def previous(t,lens):
 v=t.roll(1,0)
 v[np.cumsum([0]+list(lens[:-1]))]=0
 return v

def within(p,vl,y,c,h):
    means=[]
    for idx in np.split(np.arange(len(c)),np.cumsum(vl)[:-1]):
        u=idx[(~y[idx])&(h[idx]|c[idx])]
        if len(np.unique(c[u]))==2:means.append(roc_auc_score(c[u],p[u]))
    assert len(means) in (28,42)
    return float(100*np.mean(means))

from sklearn.tree import DecisionTreeRegressor
from scipy.special import expit
import pickle
def design(x,lens):
    cur=x[:,2:]
    diff=cur-previous(cur,lens)
    return torch.cat([cur,diff],1).cpu().numpy()
def boost(z,f,y,mask,depth):
    idx=np.flatnonzero(mask)
    a=z.astype(float).copy()
    trees=[]
    for i in range(24):
        pr=expit(a[idx])
        w=(pr*(1-pr)).clip(.04)
        residual=(y[idx].astype(float)-pr)/w
        tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=max(64,len(idx)//200),random_state=42+i)
        tree.fit(f[idx],residual,sample_weight=w)
        a+=.1*tree.predict(f).clip(-2,2)
        trees.append(tree)
    return trees
def fit(d,parts,arm,ref):
    depth=2 if arm=='shallow' else 4
    x,lens,y,c,h,_=parts[0]
    v,vl,vy,vc,vh,keys=parts[1]
    f=design(x,lens);fv=design(v,vl)
    zs=x[:,:2].cpu().numpy()
    zv=v[:,:2].cpu().numpy().astype(float)
    trees=[]
    for j,target,mask in [(0,y,np.ones_like(y)),(1,c,~y)]:
        trees.append(boost(zs[:,j],f,target,mask,depth))
    path=R/(d+arm+'.pkl')
    with path.open('xb') as out:pickle.dump(trees,out)
    for j,head in enumerate(trees):
        for tree in head:zv[:,j]+=.1*tree.predict(fv).clip(-2,2)
    q,k=expit(zv).T
    k[v[:,1].cpu().numpy()<-13.7]=0
    p=q+(1-q)*k
    dest=R/(d+arm+'.npz')
    np.savez(dest,keys=keys,y=vy,c=vc,q=q,p=p)
    with np.load(dest,allow_pickle=False) as ar:
        assert np.array_equal(ar['keys'],keys) and np.array_equal(ar['y'],vy) and np.array_equal(ar['c'],vc)
        q,p=ar['q'],ar['p']
    assert np.isfinite(q+p).all() and (p>=q).all()
    metrics=diagnostics((None,q,p,None),parts[1])
    for name,sc,target in [('step',q,vy),('prefix',p,vc)]:
        for j,m in enumerate([np.ones_like(target),target|~vh,target|vh]):
            assert abs(100*roc_auc_score(target[m],sc[m])-metrics[name][j])<1e-7
    print(d,arm,metrics['prefix'],flush=True)
    return dict(within=within(p,vl,vy,vc,vh),**metrics)

def gate():
    z=torch.randn(10,81)
    a=design(z,[4,6])
    assert np.array_equal(a[4:],design(z[4:],[6])) and np.array_equal(a[:2],design(z[:2],[2]))
    print('PASS temporal feature causality and reset',flush=True)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    d=sys.argv[1]
    assert d in ('Logic','Factuality')
    parts,ref=get_data(d)
    assert not set(parts[0][-1])&set(parts[1][-1])
    result=dict(layer=layers[d],read_depth=32,first_depth=layers[d],domain=d,reference=ref)
    for arm in ['shallow','deep']:
        result[arm]=fit(d,parts,arm,ref)
    result['verified']=True
    f=R/(d+'.json')
    f.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False));f.with_suffix('.tmp').replace(f)
    print('VERIFIED',d,flush=True)
