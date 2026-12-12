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

def novelty(z,lens):
    # Exclusive max over earlier retained positions of this trajectory.
    assert len(z)==sum(lens)
    out=[]
    for x in z.split(lens):
        seen=F.pad(x[:-1].cummax(0).values,(0,0,1,0))
        repeat=torch.minimum(x,seen)
        out.append(torch.cat([x-repeat,repeat],dim=1))
    return torch.cat(out)

def gate():
    a=torch.rand(14,6,device='cuda')
    y=novelty(a,[7,1,6])
    torch.testing.assert_close(novelty(a[:5],[5]),y[:5])
    torch.testing.assert_close(novelty(a[7:],[1,6]),y[7:])
    torch.testing.assert_close(y[:,:6]+y[:,6:],a)
    assert not y[[0,7,8],6:].any()
    z=torch.randn(14,3,device='cuda',requires_grad=True)
    x=_NativeFilter.apply(z,[7,1,6])
    ref=torch_filter(z.double().cpu(),[7,1,6]).to(z)
    torch.testing.assert_close(x,ref)
    grad=torch.randn_like(x[:,:2])
    gg=lambda t:torch.autograd.grad(t[:,:2],z,grad,retain_graph=True)[0]
    torch.testing.assert_close(gg(x),gg(ref))
    assert not torch.autograd.grad(x[:,1].sum(),z)[0][:,0].any()
    print('PASS causal reset identity and filter gradient checks',flush=True)

@torch.no_grad()
def landmarks(d,parts):
    x=parts[0][0]
    mu=x.mean(0)
    sig=x.std(0).clamp_min(1e-5)
    idx=torch.randperm(len(x),generator=torch.Generator().manual_seed(42))[:1024]
    unit=lambda v:F.normalize((v-mu)/sig,dim=1)
    bank=unit(x[idx])
    # Standardize each cosine on TRAIN, suppress very large self hits.
    def cos(t):return torch.cat([unit(u)@bank.T for u in t.split(2048)])
    a=cos(x)
    b=cos(parts[1][0])
    sd,mean=torch.std_mean(a,dim=0)
    sd=sd.clamp_min(1e-5)
    def activate(y):return ((y-mean)/sd-1).clamp_(0,3)
    a,b=activate(a),activate(b)
    scale=(sum(t.square().sum() for t in x.split(2048))/len(x)/(a.square().sum(1).mean().clamp_min(1e-8))).sqrt()
    assert torch.isfinite(scale)
    torch.save(dict(mu=mu,sig=sig,bank=bank,mean=mean,sd=sd,scale=scale,idx=idx),R/(d+'.map.pt'))
    return a*scale,b*scale

class Model(nn.Module):
 def __init__(self,width):
    super().__init__()
    self.base=StateModel(5120)
    self.add=nn.Linear(width-5120,3,bias=False)
    nn.init.zeros_(self.add.weight)
 def forward(self,x,lens):
    z=torch.cat([h(x[:,:5120]) for h in (self.base.step,self.base.recovery,self.base.reentry)],1)
    return _NativeFilter.apply(z+self.add(x[:,5120:]),lens)[:,:2]
def fit(d,parts,arm,ref):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    x,lens,y,c,h,_=parts[0]
    v,vl,vy,vc,vh,keys=parts[1]
    tx=x.split(lens);vv=v.split(vl)
    ys=torch.as_tensor(y,device=x.device).split(lens)
    cs=torch.as_tensor(c,device=x.device).split(lens)
    model=Model(x.shape[1]).cuda()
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
            feasible=ds[0]>=0 and ds[2]>=0 and min(ds[1],dp[1])>=-1 and dp[0]>0 and dp[2]>0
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
    return dict(epoch=best['epoch'],epochs=ep,**metrics)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    d=sys.argv[1]
    a=load(d)
    assert not set(a[0][-1])&set(a[1][-1])
    result=dict(layer=layers[d],domain=d,reference=reference(d,a[1]))
    emb=landmarks(d,a)
    for arm in ['landmark','memory']:
        parts=[(torch.cat([z[0],f if arm=='landmark' else novelty(f,z[1])],1),*z[1:]) for z,f in zip(a,emb)]
        result[arm]=fit(d,parts,arm,result["reference"])
        del parts
        torch.cuda.empty_cache()
    result['verified']=True
    f=R/(d+'.json')
    f.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False));f.with_suffix('.tmp').replace(f)
    print('VERIFIED',d,flush=True)
