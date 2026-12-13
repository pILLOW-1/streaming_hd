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
 delta=estimate(X,V,q,t.y,np.ones(len(q),bool))
 step=expit(logit(u)+.5*delta)
 out=dict(domain=d,source=m.sha(HERE/'proto.py'),base=metrics(u,b,yy,cc,J),val={},test='NOT_RUN')
 for a in range(1,5):
  if a==1:x,z=X,V
  if a==2:x,z=smooth(X,L),smooth(V,M)
  if a==3:x,z=smooth(X,L,True).neg_().add_(X),smooth(V,M,True).neg_().add_(V)
  if a==4:
   X.square_();V.square_()
   x,z=smooth(X,L),smooth(V,M)
  shift=estimate(x,z,k,t.c,t.y==0)
  del x,z
  for key,start,strength in [('half',orig,.5),('quarter',route,.25)]:
   name=f'R{a}_{key}'
   pred=expit(logit(start)+strength*shift)
   pv=step+(1-step)*pred
   score=metrics(step,pv,yy,cc,J)
   assert abs(score[3]-100*roc_auc_score(cc,pv))<1e-6
   out['val'][name]=score
   print(name,np.round(np.array(score)-out['base'],3),flush=True)
   snap(home/(name+'.npz'),position_id=v.keys,q=step,p=pv)
 write(home/'SCREEN.json',out)
run()

