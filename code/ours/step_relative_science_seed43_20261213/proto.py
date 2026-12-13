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
regs=[10.]
def ridge(z,y,c,i,j):
 # Sample-balanced covariance. Joint moment matrix, independent targets and coefficients.
 X=z[i];mu=X.mean(0);X-=mu
 target=y[i,None]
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
 return pr.reshape(len(j),len(regs),1).cpu().numpy()
def main():
 m.setup()
 data=Inputs(d,layer,['train','test'])
 t,v=data.data['train'],data.data['test']
 assert not set(t.group)&set(v.group)
 L,I=meta(t);M,J=meta(v)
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
 step=expit(logit(q)+.6*K[:,0,0])
 del Z,K

 assert d=='Science'
 q=q.astype(float);p=p.astype(float)
 k=np.clip((p-q)/np.maximum(1-q,1e-10),0,1)
 b=np.empty_like(q)
 for i in J:
  h=1-np.cumprod(1-np.r_[0.,q[i][:-1]])
  prev=np.r_[0.,p[i][:-1]]
  g=np.abs(np.clip(k[i]/np.maximum(1e-8,h),0,1)-np.clip(prev/np.maximum(1e-8,h),0,1))
  state=0.
  for j,tg in zip(i,g):
   state=q[j]+(1-q[j])*((1-tg)*state+tg*k[j])
   b[j]=state
 u=step
 b=np.maximum(b,u)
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
