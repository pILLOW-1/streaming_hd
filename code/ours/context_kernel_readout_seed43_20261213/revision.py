from pathlib import Path
import time,os,json,hashlib,sys
import numpy as np
root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_bytes())
base=root.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(o,allow_nan=False));t.replace(p)
def pair(x,y):
 y=np.sort(y)
 return np.array([.5*(y.searchsorted(x,'left')+y.searchsorted(x,'right')).sum(),len(x)*len(y)])
def metrics(q,p,y,c,idx):
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 u=c&~y&h;r=~c&h
 total=pair(p[u],p[r]);same=sum(pair(p[i][u[i]],p[i][r[i]]) for i in idx)
 def auc(v):return 100*v[0]/v[1]
 def measure(s,t):return [auc(pair(s[t],s[~t&j])) for j in [np.ones(len(y),bool),~h,h]]
 return measure(q,y)+measure(p,c)+[auc(total-same)]
def logit(x):
 t=x.clip(1e-6,1-1e-6)
 return np.log(t/(1-t))
def matrix(q,p):
 k=np.divide(p-q,1-q,out=np.zeros_like(q),where=q<1).clip(0,1)
 x=[q,k,p]
 cols=list(x);t=np.arange(len(q));cols.append(np.log1p(t))
 ranks=[]
 for v in x:
  a=logit(v);prev=np.r_[0,a[:-1]];peak=np.maximum.accumulate(a)
  age=t-np.maximum.accumulate(t*(a==peak))
  cols.extend([prev,a-prev,a-peak,age])
  for L in [2,8,32]:
   avg=(np.cumsum(a)-np.r_[np.zeros(min(L,len(t))),np.cumsum(a)[:-L]])/np.minimum(t+1,L)
   cols.extend([avg,a-avg])
  rank=np.array([((v[:i]<v[i]).sum()+.5*(v[:i]==v[i]).sum()+.5)/(i+1) for i in t])
  ranks.extend([rank,np.diff(rank,prepend=.5)])
 return np.stack(cols+ranks,1)
def revise(X,t,x,train,valid,weights):
 # Second-order logistic boosting, depth two. Thresholds fit on training folds only.
 cut=np.unique(np.linspace(0,1,17)[1:-1]);thr=np.quantile(X[train],cut,axis=0)
 bins=np.stack([np.searchsorted(b,u,side='right') for b,u in zip(thr.T,X.T)],1)
 n=bins.shape[1];bins+=16*np.arange(n)
 z=logit(x);out=z.copy()
 def apply(i,test,depth):
  g=grad[i].sum();h=hess[i].sum()
  if depth==0 or len(i)<120:
   delta=.1*np.clip(g/(h+10),-2,2)
   out[i]+=delta;out[test]+=delta
   return
  ix=bins[i].ravel()
  def calc(a):return np.bincount(ix,np.repeat(a[i],n),minlength=n*16).reshape(n,16).cumsum(1)
  G=calc(grad);H=calc(hess)
  gain=G**2/(H+10)+(g-G)**2/(h-H+10)-g*g/(h+10)
  gain[(H<3)|(h-H<3)]=-np.inf
  if gain.max()<=0:return apply(i,test,0)
  j,l=np.unravel_index(gain.argmax(),gain.shape)
  mi=bins[i,j]<=16*j+l;mt=bins[test,j]<=16*j+l
  apply(i[mi],test[mt],depth-1);apply(i[~mi],test[~mt],depth-1)
 for _ in range(40):
  v=1/(1+np.exp(-out));grad=(t-v)*weights;hess=v*(1-v)*weights
  apply(train,valid,2)
 pred=1/(1+np.exp(-out[valid]))
 return np.where((x[valid]==0)|(x[valid]==1),x[valid],pred)
