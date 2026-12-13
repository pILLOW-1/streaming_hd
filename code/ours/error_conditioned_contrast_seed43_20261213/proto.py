import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from revision import matrix,metrics,revise,logit
from sklearn.metrics import roc_auc_score
cfg=m.rd(HERE/'config.json')
d=['Science','Logic','Factuality'][int(sys.argv[1])]
home=ROOT/d;home.mkdir(exist_ok=True,parents=True)
owner=(home/'owner').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
pin=cfg['pins'][d];layer=pin['layer']
def meta(t):
 L=[len(r['retained_original_step_ids']) for r in t.records]
 return L,np.split(np.arange(len(t.y)),np.cumsum(L)[:-1])
from scipy.special import expit,logit
def estimate(X,V,raw,truth,mask):
 i=torch.as_tensor(np.flatnonzero(mask),device='cuda')
 train=X[i];center=train.mean(0);train.sub_(center)
 prior=torch.as_tensor(raw[mask],device='cuda',dtype=torch.float32)
 t=torch.as_tensor(truth[mask],device='cuda',dtype=torch.float32)
 grad=train.T@(t-prior)
 W=prior*(1-prior)
 train.mul_(W.sqrt()[:,None])
 cov=train.T@train
 cov.diagonal().add_(cov.diagonal().mean().clamp_min(1e-6))
 beta=torch.linalg.solve(cov.double(),grad.double()).float()
 change=(V@beta-center@beta).cpu().numpy()
 assert np.isfinite(change).all()
 return change.clip(-2,2)
def smooth(x,lengths,past=False):
 a=torch.empty_like(x);offset=0
 for n in lengths:
  t=torch.arange(n,device=x.device)
  h=(t[:,None]-t).float()
  weight=torch.softmax((-h/8).masked_fill(h<int(past),-torch.inf),dim=1)
  if past:weight[0]=0
  a[offset:offset+n]=weight@x[offset:offset+n]
  offset+=n
 assert offset==len(x)
 return a
def conditional(q,p):
 return np.divide(p-q,1-q,out=np.zeros_like(q),where=q<1).clip(0,1)
def run():
 m.setup()
 inputs=Inputs(d,layer,['train','val'])
 t,v=inputs.data['train'],inputs.data['val']
 assert not set(t.group)&set(v.group)
 with np.load(ROOT.parent/cfg['cross']/d/'TRAIN_OOF.npz') as f:
  assert np.array_equal(f['position_id'],t.keys)
  q,p,_=f['pred'].T
 f=ROOT.parent/cfg['base']/d/w.ARM/f'layer_{layer:02d}'/'val.npz'
 assert m.sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  assert all(np.array_equal(z[n],a) for n,a in [('position_id',v.keys),('y',v.y),('c',v.c)])
  u=z['probability'][:,0];b=z['probability'][:,:2].sum(1)
 k=conditional(q,p);orig=conditional(u,b);route=orig
 L,I=meta(t);M,J=meta(v);yy,cc=v.y.astype(bool),v.c.astype(bool)
 if d=='Science':
  src=ROOT.parent/cfg['prior_score']
  with np.load(src/'Science.T2.val.npz') as f:
   assert np.allclose(metrics(f['q'],f['p'],yy,cc,J),m.rd(src/'Science.json')['val']['2'])
   route=conditional(f['q'],f['p'])
 X,V=[torch.cat(inputs.rows[part]).cuda() for part in ['train','val']]
 del inputs
 std,mean=torch.std_mean(X,0);std.clamp_min_(1e-4)
 for x in [X,V]:x.sub_(mean).div_(std).clamp_(-5,5)
 def view(x,Q,P,lengths,a):
  # Historical attention is strictly causal. Exclude the diagonal.
  out=torch.empty_like(x)
  off=0
  for n in lengths:
   z=x[off:off+n];pos=torch.arange(n,device=z.device)
   prior=torch.as_tensor(Q[off:off+n] if a!=4 else P[off:off+n],device=z.device,dtype=z.dtype)
   dt=pos[:,None]-pos
   w=(prior.clamp_min(1e-6).log()[None,:]-dt/12.).masked_fill(dt<=0,-1e5).softmax(1)
   w[0]=0
   ref=w@z
   mass=(1-(1-prior.clamp(0,1)).cumprod(0)).roll(1);mass[0]=0
   if a==1:feat=z-ref
   elif a==2:feat=z*ref
   elif a==3:feat=(z-ref).abs()
   else:feat=z*ref
   out[off:off+n]=feat*mass[:,None]
   off+=n
  assert off==len(x)
  return out
 with np.load(ROOT.parent/cfg['prior_ridge']/d/'val.npz') as f:
  assert np.array_equal(f['position_id'],v.keys)
  step=f['q']
 out=dict(domain=d,source=m.sha(HERE/'proto.py'),base=metrics(u,b,yy,cc,J),val={},test='NOT_RUN')
 history=np.concatenate([np.maximum.accumulate(np.r_[False,t.c[i][:-1].astype(bool)]) for i in I])
 for a in range(1,5):
  x=view(X,q,p,L,a);z=view(V,u,b,M,a)
  torch.testing.assert_close(view(V[:4],u[:4],b[:4],[4],a),z[:4],rtol=.001,atol=.0001) if M[0]>=4 else None
  for mode,mask in [('All',t.y==0),('UR',(t.y==0)&history)]:
   shift=estimate(x,z,k,t.c,mask)
   for key,start,strength in [('Base',orig,.25),('Route',route,.25)]:
    if key=='Route' and d!='Science':continue
    for tag,step0 in [('WD',u),('K1',step)]:
     name=f'C{a}_{mode}_{key}_{tag}'
     pred=expit(logit(start)+strength*shift)
     pv=step0+(1-step0)*pred
     score=metrics(step0,pv,yy,cc,J)
     assert abs(score[3]-100*roc_auc_score(cc,pv))<1e-6
     out['val'][name]=score
     print(name,np.round(np.array(score)-out['base'],3),flush=True)
     snap(home/(name+'.npz'),position_id=v.keys,q=step0,p=pv)
  del x,z
 write(home/'SCREEN.json',out)
run()

