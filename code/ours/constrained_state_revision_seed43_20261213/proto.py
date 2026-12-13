import json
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
import temporal
regs=[.1,1.,10.]
def ridge(z,y,c,i,j):
 # Sample-balanced covariance. Joint moment matrix, independent targets and coefficients.
 X=z[i];mu=X.mean(0);X-=mu
 target=torch.stack([y[i],c[i]*(1-y[i]),(1-c[i])],1)
 mean=target.mean(0);target-=mean
 cov=(X.T@X)/len(i);rhs=X.T@target/len(i)
 scale=cov.diag().mean()
 mat=cov.double()
 del cov,X
 coefs=[]
 for reg in regs:
  C=mat.clone();C.diagonal().add_(reg*scale)
  coefs.append(torch.cholesky_solve(rhs.double(),torch.linalg.cholesky(C)).float())
  del C
 W=torch.stack(coefs,dim=1).flatten(1)
 # Use TRAIN mean and SD of scores, never eval statistics.
 std=(W*(mat.float()@W)).sum(0).clamp_min(1e-10).sqrt()
 pr=(z[j]@W-mu@W)/std
 return pr.reshape(len(j),len(regs),3).cpu().numpy()
def duration(tq,tp,trho,train_idx,ty,tc,q,p,idx):
 cond=conditional
 vr=np.zeros_like(q)
 def sig(v):return 1/(1+np.exp(-np.clip(v,-40,40)))
 def logit(v):
  u=v.clip(1e-6,1-1e-6);return np.log(u/(1-u))
 def channels(a,b,rho,I):
  a,b,rho=[x.astype(float) for x in (a,b,rho)]
  ks=cond(a,b)
  out=np.zeros((len(a),14))
  for i in I:
   U=np.zeros(4);R=U.copy();ever=0.
   for j in i:
    u=U.sum();r=R.sum()
    rate=np.clip((u-ks[j])/u,0,1) if u>1e-7 else 0.
    keep=u*(1-rate)
    enter=np.clip(ks[j]-keep,0,r)
    def shift(x):return np.array([0,x[0],x[1],x[2]+x[3]])
    decay=enter/max(r,1e-12)
    z=U/max(u,1e-12);w=R/max(r,1e-12)
    out[j]=np.r_[u,r,rate,decay,z[:3],w[:3],u*z[0],r*w[0],rate*z[0],decay*w[0]]
    nu=(1-a[j])*(1-rate)*shift(U);nu[0]=a[j]+(1-a[j])*enter
    nr=(1-a[j])*(1-decay)*shift(R);nr[0]=(1-a[j])*u*rate
    ever+=a[j]*(1-ever)
    U=nu*b[j]/max(nu.sum(),1e-14)
    R=nr*max(0,ever-b[j])/max(nr.sum(),1e-14)
  return out
 tx=channels(tq,tp,trho,train_idx);vx=channels(q,p,vr,idx)
 def fit(X,k,c,y,keep,cols):
  f=keep & (~y) & (k>0) & (k<1)
  x=X[f][:,cols];m=x.mean(0);s=x.std(0).clip(.05)
  x=((x-m)/s).clip(-4,4)
  t=c[f];z=logit(k[f]);w=np.zeros(len(cols))
  for it in range(20):
   h=sig(z+x@w)
   v=np.linalg.solve(x.T@((h*(1-h))[:,None]*x)+100*np.eye(len(w)),x.T@(t-h)-100*w)
   w+=v
   if np.linalg.norm(v)<1e-7:break
  def delta(Z):return (((Z[:,cols]-m)/s).clip(-4,4)@w).clip(-2,2)
  return delta
 tk=cond(tq,tp);vk=cond(q,p)
 def change(x,inc):return np.where((x==0)|(x==1)|(inc==0),x,sig(logit(x)+inc))
 model=fit(tx,tk,tc,ty,np.ones(len(tc),bool),list(range(14)))
 dlt=model(vx)
 return change(vk,dlt)
def main():
 m.setup()
 data=Inputs(d,layer,['train','test'])
 t,v=data.data['train'],data.data['test']
 assert not set(t.group)&set(v.group)
 L,I=meta(t);M,J=meta(v)
 with np.load(ROOT.parent/cfg['cross']/d/'TRAIN_OOF.npz') as f:
  assert np.array_equal(f['position_id'],t.keys)
  tq,tp,trho=f['pred'].T
 f=ROOT.parent/cfg['base']/d/w.ARM/'test.npz'
 assert m.sha(f)==pin['test_sha']
 with np.load(f) as z:
  assert all(np.array_equal(z[n],a) for n,a in [('position_id',v.keys),('y',v.y),('c',v.c)])
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
 X,V=[torch.cat(data.rows[part]).cuda() for part in ['train','test']]
 del data
 assert torch.isfinite(X).all() and torch.isfinite(V).all()
 assert (home/'TEST_STARTED.json').exists()==False
 with (home/'TEST_STARTED.json').open('x') as fp:json.dump(dict(domain=d,source=m.sha(HERE/'proto.py'),config=m.sha(HERE/'config.json'),utc=time.time()),fp)
 torch.backends.cuda.matmul.allow_tf32=True
 sd,mean=torch.std_mean(X,0)
 Z=(torch.cat([X,V])-mean).div_(sd.clamp_min(1e-4)).clamp_(-5,5)
 it=torch.arange(len(X),device='cuda');iv=torch.arange(len(V),device='cuda')+len(X)
 y=torch.tensor(t.y,dtype=torch.float32,device='cuda')
 c=torch.tensor(t.c,dtype=torch.float32,device='cuda')
 K=ridge(Z,y,c,it,iv)
 step=expit(logit(q)+.6*K[:,2 if d=='Science' else 1,0])
 del Z,K
 k=conditional(q,p)
 peak=np.concatenate([np.maximum.accumulate(np.r_[0,p[i][:-1]]) for i in J])
 if d=='Factuality':
  k=duration(tq,tp,trho,I,t.y.astype(bool),t.c.astype(bool),q,p,J)
 if d=='Science':
  torch.backends.cuda.matmul.allow_tf32=False
  rows={r['sample_id']:r for r in t.records}
  blocks=[]
  for seed in cfg['seeds']:
   with np.load(ROOT.parent/cfg['audit']/(d+str(seed)+'base.audit.npz')) as f:
    xx,yy,cc,_,_=temporal.pack(f,rows)
    blocks.append((xx,yy,cc))
  xx,yy,cc=map(np.concatenate,zip(*blocks))
  ev=np.concatenate([temporal.matrix(q[j],p[j]) for j in J])
  ii=np.flatnonzero(~yy);jj=len(xx)+np.arange(len(ev))
  xx=np.concatenate([xx,ev])
  old=temporal.revise(xx[:,:-6],np.r_[cc,np.zeros(len(ev),bool)],xx[:,1],ii,jj)
  # Match the development T2 step composition before recovering conditional mass.
  tmp=temporal.revise(xx[:,:-6],np.r_[yy,np.zeros(len(ev),bool)],xx[:,0],np.arange(len(yy)),jj)
  old=conditional(tmp,tmp+(1-tmp)*old)
  for x in (X,V):x.sub_(mean).div_(sd.clamp_min(1e-4)).clamp_(-5,5).square_()
  shift=estimate(smooth(X,L),smooth(V,M),conditional(tq,tp),t.c,t.y==0)
  k=expit(logit(old)+.25*shift)
 target=q+(1-q)*k
 if d=='Factuality':
  clip=lambda z:logit(z.clip(1e-6,1-1e-6))
  mid=expit(.5*(clip(step)+clip(target)))
  conflict=step>target
  u=np.where(conflict,mid,step);b=np.where(conflict,mid,target)
 else:
  b=target+peak*(step-q)*(1-k)
  u=np.minimum(step,b)
 assert np.isfinite(u+b).all() and np.all((0<=u)&(u<=b)&(b<=1+1e-6))
 dest=home/'test.npz'
 snap(dest,position_id=v.keys,y=v.y,c=v.c,q=u,p=b)
 audit(dest,v,J,q,p)
def audit(dest,v,J,q,p):
 with np.load(dest) as a:
  assert all(np.array_equal(a[n],t) for n,t in [('position_id',v.keys),('y',v.y),('c',v.c)])
  assert len(set(v.keys))==len(v.keys)
  y,c=a['y'].astype(bool),a['c'].astype(bool)
  hist=np.concatenate([np.cumsum(z)[:-1]>0 for z in [np.r_[0,c[i]] for i in J]])
  def check(u,b):
   vals=metrics(u,b,y,c,J)
   for j,(s,t) in enumerate([(u,y),(b,c)]):
    for k,mask in enumerate([np.ones(len(y),bool),~hist,hist]):
     sel=t|mask
     assert abs(100*roc_auc_score(t[sel],s[sel])-vals[3*j+k])<1e-6
   return vals
  summary=dict(domain=d,arm=cfg['choices'][d],source=m.sha(HERE/'proto.py'),base=check(q,p),val={'Selected':check(a['q'],a['p'])},positions=len(v.keys),sha=m.sha(dest),status='TEST_ACCEPTED_FROM_SAVED_PREDICTIONS',extra_inference='WAIVED')
  summary['test']=summary.pop('val')
 write(home/'SCREEN.json',summary)
main()
