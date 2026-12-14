import numpy as np, json, hashlib
from pathlib import Path

def auc(x,y):
 a=np.sort(x[y]); b=x[~y]
 return float((a.searchsorted(b,'left')+a.searchsorted(b,'right')).mean()/-2/len(a)+1)

def analyze(path,d,pin):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==pin['val_prediction_sha256']
 with np.load(path,allow_pickle=False) as z:
  keys=z['position_id'].astype(str).tolist()
  y,c=[z[k].astype(bool) for k in ['y','c']]
  q=z['probability'][:,0].astype(float);p=z['probability'][:,:2].sum(1).astype(float)
  rho=z['rho'].astype(float).ravel()
 assert len(keys)==len(set(keys))==len(p) and np.all(~y|c)
 for x,z,k in [(q,y,'step'),(p,c,'prefix')]:
  assert abs(auc(x,z)-pin['metrics'][k+'_AUROC'])<3e-5
 names,steps=zip(*(s.rsplit(':',1) for s in keys));steps=np.array(steps,int)
 seq=np.split(np.arange(len(p)),np.flatnonzero(np.array(names[1:])!=np.array(names[:-1]))+1)
 assert len(set(names))==len(seq) and all((np.diff(steps[ii])>0).all() for ii in seq)
 lag=lambda x:np.concatenate([np.r_[0,x[ii][:-1]] for ii in seq])
 prev=lag(p);M=lag(np.concatenate([1-np.cumprod(1-q[ii]) for ii in seq]))
 den=(1-q)*(M-prev);ok=den>=cfg['eta_floor']
 eta=np.zeros_like(p)
 eta[ok]=((p-q-(1-q)*prev*(1-rho))[ok]/den[ok])
 eta=np.clip(eta,0,1)
 err=abs(q+(1-q)*(prev*(1-rho)+(M-prev)*eta)-p)
 assert err[ok].max()<4e-6 and err.max()<2e-5
 h=np.concatenate([np.r_[False,np.maximum.accumulate(c[ii])[:-1]] for ii in seq]).astype(bool)
 fold=np.zeros(len(p),int)
 for k,j in enumerate(np.random.default_rng(43).permutation(len(seq))):fold[seq[j]]=k%3
 def metrics(s):
  assert np.isfinite(s).all() and s.min()>=-1e-7 and s.max()<=1.000001
  def score(mask):
   v=s[mask];z=c[mask]
   a=auc(v,z)
   neg=np.sort(v[~z]);pos=v[z]
   assert abs(a-(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()*.5/len(neg))<1e-9
   return round(100*a,5)
  vals=[score(flag) for flag in (c|~c,c|~h,c|h)]
  assert abs(vals[0]-np.average(vals[1:],weights=[(~c&~h).sum(),(~c&h).sum()]))<.0001
  return vals
 starts=np.zeros(len(p),bool);starts[[i[0] for i in seq]]=True
 def run(arm,grid,ev):
  rr,ee,qq=grid.T
  out=np.empty((len(q),len(grid)))
  state=np.zeros(len(grid),np.int8);v=np.zeros(len(grid))
  for i in range(len(q)):
   if starts[i]:state.fill(0);v.fill(0)
   a=rho[i]>rr
   b=ev[i]>ee
   if arm<3:
    v=q[i]+(1-q[i])*(v*(~a)+(M[i]-v)*(ev[i] if arm==1 else b))
   else:
    new=q[i]>qq;fix=(state==1)&a;back=(state==2)&b
    v=np.where(new,q[i],np.where(fix,1-rho[i],np.where(back,ev[i],v)))
    state=np.where(new|back,1,np.where(fix,2,state))
   out[i]=v
  return out.T.copy()
 import itertools
 result={'WD':metrics(p)}
 masks=[fold!=i for i in range(3)]+[fold>=0]
 for arm in (1,2,3):
  grid=np.array([list(t)+[0.]*(3-arm) for t in itertools.product(cfg['grid'],repeat=arm)])
  x=run(arm,grid,eta)
  scores=np.array([[auc(v[mask],c[mask]) for v in x] for mask in masks])
  best=scores.argmax(1)
  oof=x[best[fold],np.arange(len(p))]
  alt=run(arm,grid[best[:3]],np.where(ok,eta,1.))
  result['E'+str(arm)]=dict(oof=metrics(oof),alternative=metrics(alt[fold,np.arange(len(p))]),thresholds=grid[best,:arm].tolist(),full=metrics(x[best[-1]]))
  del x
 return dict(domain=d,sha=pin['val_prediction_sha256'],n=len(p),trajectories=len(seq),step=100*auc(q,y),unknown=int((~ok).sum()),unknown_after_first=int((~ok&~starts).sum()),error=float(err.max()),result=result)
