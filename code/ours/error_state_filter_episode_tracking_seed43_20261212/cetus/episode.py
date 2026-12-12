import os,sys,json,hashlib,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import numpy as np
import torch
R=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/error_state_filter_episode_tracking_seed43_20261212/checkpoints')
def init():torch.set_num_threads(int(os.getenv('NTHREADS','2')))
from sklearn.metrics import roc_auc_score
from verify import check
layers={'Math':47,'Science':47,'Logic':48,'Multi-hop':48,'Factuality':47}
def load(d):
    from bridge import Inputs,m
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
def pairs(a):
 x,lens,y,c,h,keys=a
 inds=np.arange(len(c))
 end=np.repeat(np.cumsum(lens),lens)
 onset=c & ~np.roll(c,1)
 starts=np.cumsum([0]+lens[:-1])
 onset[starts]=c[starts]
 lens2=end[onset]-inds[onset]-1
 j=np.repeat(inds[onset],lens2)
 t=j+1+np.arange(len(j))-np.repeat(np.cumsum(lens2)-lens2,lens2)
 n=np.cumsum(~c)
 return j,t,n[j]==n[t]
def tensor(v):return torch.as_tensor(v,device='cpu')
def bucket(d):return torch.bucketize(d,tensor([1,3,7,15]))
class Head(torch.nn.Module):
 def __init__(self,arm):
    super().__init__()
    self.arm=arm
    if arm!='B':self.w=torch.nn.Linear(5120,1)
    if arm!='A':self.h=torch.nn.Parameter(torch.zeros(5))
    if arm=='D':
        self.k=torch.nn.Linear(5120,32,bias=False)
        self.r=torch.nn.Linear(5120,32,bias=False)
 def forward(self,x,j,t,dist):
    v=self.w(x[t]).flatten() if self.arm!='B' else 0
    if self.arm!='A':v=v+self.h[bucket(dist)]
    if self.arm=='D':v=v+(self.k(x[j])*self.r(x[t])).sum(-1)/32**.5
    return v
@torch.no_grad()
def scores(net,x,j,t,dist):
 z=net.w(x).flatten()[tensor(t)] if net.arm!='B' else 0
 if net.arm!='A':z=z+net.h[bucket(tensor(dist))]
 if net.arm=='D':
    k=net.k(x);q=net.r(x)
    for start in range(0,len(t),65536):
        sl=slice(start,start+65536)
        z[sl]+=(k[tensor(j[sl])]*q[tensor(t[sl])]).sum(-1)/32**.5
 return z.numpy()
def run(dom):
 init()
 torch.backends.cuda.matmul.allow_tf32=False
 train,val=load(dom)
 assert not set(train[-1])&set(val[-1])
 x=train[0].float()
 v,lens,y,c,_,keys=val
 v=v.float()
 f=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209/checkpoints')/dom/'CurrentStepFilterWD1e2'
 meta=json.loads((f/'FROZEN.json').read_text())
 path=f/('layer_%02d'%layers[dom])/'val.npz'
 assert meta['layer']==layers[dom] and hashlib.sha256(path.read_bytes()).hexdigest()==meta['val_prediction_sha256']
 with np.load(path,allow_pickle=False) as ar:
    assert all(np.array_equal(ar[k],q) for k,q in [('position_id',keys),('y',y),('c',c)])
    p=ar['probability'].astype(float)[:,:2].sum(1)
 crossing=(p>=.5)&(np.roll(p,1)<.5)
 starts=np.cumsum([0]+lens[:-1])
 crossing[starts]=p[starts]>=.5
 prev=np.roll(np.maximum.accumulate(np.where(crossing,np.arange(len(p)),-1)),1)
 prev[prev<np.repeat(starts,lens)]=-1
 prev[starts]=-1
 j,t,b=pairs(train)
 dist=t-j
 n=np.bincount(dist);pos=np.bincount(dist,weights=b)
 w=np.where(b,pos[dist],n[dist]-pos[dist])
 use=np.flatnonzero((pos[dist]>0)&(pos[dist]<n[dist]))
 wt=tensor((n[dist]/(2*w)).astype('float32'))
 print('eligible',len(use),'of',len(t),flush=True)
 J,T,Y=pairs(val)
 age=T-J
 pred=prev[T]
 mask=pred>=0
 out=dict(domain=dom,layer=layers[dom],train_pairs=len(t),eligible=len(use),val_pairs=len(T),val_positive=int(Y.sum()),coverage=float(mask.mean()),exact=float((pred==J).mean()),selected={})
 arr=dict(j=J,t=T,target=Y,c=c,ids=keys,lens=lens,pred=pred)
 order=np.argsort(age)
 bins=np.split(order,np.flatnonzero(np.diff(age[order]))+1)
 groups=[(a[Y[a]],a[~Y[a]]) for a in bins if Y[a].any() and not Y[a].all()]
 def matched(z):
    num=den=0
    for a,g in groups:
        neg=np.sort(z[g])
        num+=.5*(neg.searchsorted(z[a],'left').sum()+neg.searchsorted(z[a],'right').sum())
        den+=len(a)*len(g)
    return 100*num/den
 rng=np.random.default_rng(43)
 gid=np.repeat(np.arange(len(lens)),lens)
 other=rng.choice(J,len(J))
 bad=gid[other]==gid[T]
 while bad.any():
    other[bad]=rng.choice(J,bad.sum())
    bad=gid[other]==gid[T]
 arr['other']=other
 for arm in 'ABCD':
    torch.manual_seed(42)
    gen=np.random.default_rng(42)
    net=Head(arm).cpu()
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    best=None
    for ep in range(1,101):
        idx=gen.choice(use,min(len(use),65536),replace=False) if len(use)>65536 else gen.permutation(use)
        for k in range(0,len(idx),1024):
            a=idx[k:k+1024]
            z=net(x,tensor(j[a]),tensor(t[a]),tensor(dist[a]))
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,tensor(b[a]).float(),weight=wt[tensor(a)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        z=scores(net,v,J,T,age)
        assert np.isfinite(z).all()
        key=(matched(z),-np.logaddexp(0,np.where(Y,-z,z)).mean())
        if best is None or key>best:
            best=key;epoch=ep;arr[arm]=z
            state={k:w.detach().clone() for k,w in net.state_dict().items()}
        if ep-epoch>=10:break
    net.load_state_dict(state)
    out['selected'][arm]=[epoch,ep,float(best[0])]
    print(arm,out['selected'][arm],flush=True)
    torch.save(state,R/(dom+arm+'.selected.pt'))
    if arm in 'CD':
        z=np.zeros(len(T),dtype='float32')
        if mask.any():z[mask]=scores(net,v,pred[mask],T[mask],T[mask]-pred[mask])
        arr['online' if arm=='D' else 'C_online']=np.where(mask,1/(1+np.exp(-np.clip(z.astype(float),-60,60))),0.)
    if arm=='D':arr['shuffle']=scores(net,v,other,T,age)
 path=R/(dom+'.val.npz')
 np.savez(path,**arr)
 out['scores']=check(path)
 for k,z in out['scores'].items():
    assert abs(matched(arr[k])-z[1])<1e-6
 out.update(verified=True,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 tmp=R/(dom+'.tmp')
 tmp.write_text(json.dumps(out,allow_nan=False))
 tmp.replace(R/(dom+'.json'))
 print('VERIFIED',dom,flush=True)
if __name__=='__main__':run(sys.argv[1])
