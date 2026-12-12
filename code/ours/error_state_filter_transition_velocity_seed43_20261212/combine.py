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

def previous(t,lens):
 v=t.roll(1,0)
 v[np.cumsum([0]+list(lens[:-1]))]=0
 return v

class Model(nn.Module):
 def __init__(self,width,arm):
    super().__init__()
    self.head=nn.Linear(5120,2)
    self.extra=nn.Linear(79,2,bias=False) if arm=='residual' else None
    if self.extra is not None:nn.init.zeros_(self.extra.weight)
 def forward(self,x,lens):
    q=x[:,:1]
    z=torch.cat([torch.logit(q,eps=1e-7),self.head(x[:,1:5121])+(0 if self.extra is None else self.extra(x[:,5121:]))],1)
    p=_NativeFilter.apply(z,lens)[:,1:2]
    return torch.cat([q,torch.maximum(p,q)],1)

def gate():
    x=torch.randn(14,5200,device='cuda')
    x[:,0]=x[:,0].sigmoid()
    m=Model(5200,'residual').cuda()
    y=m(x,[7,1,6])
    torch.testing.assert_close(y[:,0],x[:,0])
    torch.testing.assert_close(m(x[:5],[5]),y[:5])
    torch.testing.assert_close(m(x[7:],[1,6]),y[7:])
    y[:,1].sum().backward()
    assert m.head.weight.grad.isfinite().all() and m.head.weight.grad.norm()>0
    print('PASS frozen Step and trajectory resets',flush=True)
def matched(p,sizes,masks,arm):
    losses=[]
    for score,(pos,neg) in zip(p.split(sizes),masks):
        if not len(pos) or not len(neg):continue
        z=torch.logit(score,eps=1e-6)
        losses.append(F.softplus((z[neg][None,:]-z[pos][:,None]) if arm=='allstrong' else (z[neg]-z[pos])).mean())
    return torch.stack(losses).mean() if losses else p.sum()*0

def within(p,vl,y,c,h):
    means=[]
    for idx in np.split(np.arange(len(c)),np.cumsum(vl)[:-1]):
        u=idx[(~y[idx])&(h[idx]|c[idx])]
        if len(np.unique(c[u]))==2:means.append(roc_auc_score(c[u],p[u]))
    assert len(means)==121
    return float(100*np.mean(means))

def fit(d,parts,arm,ref):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    x,lens,y,c,h,_=parts[0]
    v,vl,vy,vc,vh,keys=parts[1]
    masks=[]
    for idx in np.split(np.arange(len(c)),np.cumsum(lens)[:-1]):
        if arm=='allstrong':
            masks.append(tuple(torch.as_tensor(np.flatnonzero((~y[idx])&h[idx]&(c[idx]==k)),device=x.device) for k in [True,False]))
            continue
        good=~y[idx]
        flipped=(c[idx[1:]]!=c[idx[:-1]])&good[1:]&good[:-1]&h[idx[1:]]&h[idx[:-1]]
        j=np.flatnonzero(flipped)
        pos=j+c[idx[j+1]].astype(int)
        neg=j+c[idx[j]].astype(int)
        assert c[idx[pos]].all() and not c[idx[neg]].any() and np.all(abs(pos-neg)==1)
        masks.append(tuple(torch.as_tensor(v,device=x.device) for v in [pos,neg]))
    assert sum(len(pos) for pos,_ in masks)>0
    tx=x.split(lens);vv=v.split(vl)
    ys=torch.as_tensor(y,device=x.device).split(lens)
    cs=torch.as_tensor(c,device=x.device).split(lens)
    model=Model(x.shape[1],arm).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    root=R/(d+arm)
    best=None;start=1;curve=[]
    def save(path,obj):
        tmp=path.with_suffix('.pending')
        torch.save(obj,tmp)
        tmp.replace(path)
    if root.with_suffix('.pt').exists():
        r=torch.load(root.with_suffix('.pt'),weights_only=False)
        model.load_state_dict(r['net']);opt.load_state_dict(r['opt'])
        rng.bit_generator.state=r['rng'];best=r['best'];curve=r['curve'];start=r['epoch']+1
        torch.set_rng_state(r['torch_rng']);torch.cuda.set_rng_state_all(r['cuda'])
    ep=start-1
    while ep<100 and (best is None or ep-best['epoch']<10):
        ep+=1
        for ids in batches(lens,rng.permutation(len(lens))):
            pack=lambda a:torch.cat([a[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            cc=pack(cs)
            pr=model(pack(tx),[lens[i] for i in ids])
            loss=F.binary_cross_entropy(pr[:,0],pack(ys).float())+F.binary_cross_entropy(pr[:,1],cc.float())
            loss=loss+(.1 if arm=='light' else .5)*matched(pr[:,1],[lens[i] for i in ids],[masks[i] for i in ids],arm)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=torch.cat([model(torch.cat([vv[i] for i in ids]),[vl[i] for i in ids]) for ids in batches(vl,range(len(vl)))])
            q,p=pred.double().cpu().numpy().T
            assert np.isfinite(q+p).all() and (q<=p+1e-6).all()
            pairs=[(q,vy),(p,vc)]
            rank=tuple(float(np.mean(vals)) for vals in zip(*[(auc(x,t,vh)[0],ap(x,t),np.log(np.where(t,x,1-x).clip(1e-10,1)).mean()) for x,t in pairs]))
            curve.append(dict(epoch=ep,step=auc(q,vy,vh),prefix=auc(p,vc,vh)))
            ds,dp=[[cur-base for cur,base in zip(curve[-1][key],ref[key])] for key in ['step','prefix']]
            feasible=ds[0]>=-1e-5 and ds[2]>=-.05 and min(ds[1],dp[1])>=-1 and dp[0]>0 and dp[2]>0
            rank=(int(feasible), dp[0]+0.5*dp[2] if feasible else 0., *rank)
            if best is None or rank>best['rank']:
                best=dict(rank=rank,epoch=ep)
                save(root.with_suffix('.best.pt'),dict(net=model.state_dict(),best=best,pred=(q,p),keys=keys,y=vy,c=vc))
            save(root.with_suffix('.pt'),dict(net=model.state_dict(),opt=opt.state_dict(),curve=curve,rng=rng.bit_generator.state,best=best,epoch=ep,torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
            print(d,ep,rank[0],best['epoch'],arm,time.time(),flush=True)
    obj=torch.load(root.with_suffix('.best.pt'),map_location='cpu',weights_only=False)
    assert obj['best']==best and np.array_equal(obj['keys'],keys) and np.array_equal(obj['y'],vy) and np.array_equal(obj['c'],vc)
    q,p=obj['pred']
    metrics=diagnostics((None,q,p,None),parts[1])
    for task,sc,t in [('step',q,vy),('prefix',p,vc)]:
        for j,mask in enumerate([np.ones_like(t),t|~vh,t|vh]):
            assert abs(100*roc_auc_score(t[mask],sc[mask])-metrics[task][j])<1e-7
    write=R/(d+arm+'.curve.json')
    write.write_text(json.dumps(curve,allow_nan=False))
    return dict(epoch=best['epoch'],epochs=ep,within=within(p,vl,vy,vc,vh),**metrics)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    probe=torch.tensor([.5,.5,.5,.5],requires_grad=True)
    matched(probe,[2,2],[(torch.tensor([0]),torch.tensor([1])),([],[])],'light').backward()
    assert probe.grad[0]<0 and probe.grad[1]>0 and probe.grad[2:].abs().sum()==0
    d=sys.argv[1]
    assert d=='Science'
    a=load(d,32)
    assert not set(a[0][-1])&set(a[1][-1])
    result=dict(layer=47,read_depth=32,first_depth=47,domain=d,reference=reference(d,a[1]))
    source=R.parent/'error_state_filter_aligned_token_profile_seed43_20261212'
    pf=source/(d+'.profile.pt')
    assert hashlib.sha256(pf.read_bytes()).hexdigest()=='1bf1ce279748d81877858220ed91e443914b26633e54f8c7f1b73b7e2c25d3b2'
    train,val=torch.load(pf,map_location='cpu',weights_only=True)
    scores=json.loads((source/(d+'.json')).read_text())
    assert scores['verified'] and scores['read_depth']==32 and scores['first_depth']==47
    obj=torch.load(source/(d+'innovation.best.pt'),map_location='cpu',weights_only=False)
    assert np.array_equal(obj['keys'],a[1][-1]) and np.array_equal(obj['y'],a[1][2]) and np.array_equal(obj['c'],a[1][3])
    assert obj['best']['epoch']==scores['innovation']['epoch']
    state=obj['net']
    feat=torch.cat([train,train-previous(train,a[0][1])],1)
    tq=F.linear(feat,state['h.weight'][:1],state['h.bias'][:1]).sigmoid()
    vq=torch.tensor(obj['pred'][0],dtype=torch.float32)[:,None]
    parts=[]
    for q0,raw,prof in zip([tq,vq],a,[train,val]):
        assert len(q0)==len(prof)==len(raw[0])
        parts.append((torch.cat([q0.cuda(),raw[0],prof.cuda()],1),*raw[1:]))
    src=R.parent/'error_state_filter_within_recovered_ranking_seed43_20261212'
    old=torch.load(src/'Sciencelight.best.pt',map_location='cpu',weights_only=False)
    curve=json.loads((src/'Sciencelight.curve.json').read_text())
    _,vl,vy,vc,vh,keys=parts[1]
    assert np.array_equal(old['keys'],keys) and np.array_equal(old['y'],vy) and np.array_equal(old['c'],vc)
    eq,ep=old['pred']
    k=old['best']['epoch']
    diag=diagnostics((None,eq,ep,None),parts[1])
    for name,sc,target in [('step',eq,vy),('prefix',ep,vc)]:
        assert np.allclose(diag[name],curve[k-1][name],atol=1e-7,rtol=0)
        for j,mask in enumerate([np.ones_like(target),target|~vh,target|vh]):
            assert abs(100*roc_auc_score(target[mask],sc[mask])-diag[name][j])<1e-7
    result['alllight']=dict(epoch=k,within=within(ep,vl,vy,vc,vh),**diag)
    for arm in ['allstrong','light','strong']:
        result[arm]=fit(d,parts,arm,result['reference'])
        assert np.max(np.abs(np.asarray(result[arm]['step'])-scores['innovation']['step']))<1e-5
    result['verified']=True
    f=R/(d+'.json')
    f.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False));f.with_suffix('.tmp').replace(f)
    print('VERIFIED',d,flush=True)
