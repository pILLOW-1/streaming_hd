import numpy as np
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
def revise(X,t,x,train,valid):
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
  v=1/(1+np.exp(-out));grad=t-v;hess=v*(1-v)
  apply(train,valid,2)
 pred=1/(1+np.exp(-out[valid]))
 return np.where((x[valid]==0)|(x[valid]==1),x[valid],pred)
def pack(z,rows):
 y,c=z['y'].astype(bool),z['c'].astype(bool)
 q,p=[z[key].astype(float) for key in ['q','p']] if 'q' in z else [z['probability'][:,0],z['probability'][:,:2].sum(1)]
 assert np.all(q<=p+2e-6)
 keys=z['position_id'];ids=np.array([k.rsplit(':',1)[0] for k in keys])
 idx=np.split(np.arange(len(q)),np.flatnonzero(ids[1:]!=ids[:-1])+1)
 assert len(set(ids))==len(idx)
 family=[]
 for i in idx:
  row=rows[ids[i[0]]];family.append(row['question_family_id'])
  assert np.array_equal(keys[i],[row['sample_id']+':'+str(j) for j in row['retained_original_step_ids']])
  assert np.array_equal(y[i],row['step_hallucination']) and np.array_equal(c[i],row['prefix_hallucination'])
 X=np.concatenate([matrix(q[i],p[i]) for i in idx])
 assert np.isfinite(X).all() and np.allclose(X[idx[0][:5]],matrix(q[idx[0][:5]],p[idx[0][:5]]))
 return X,y,c,idx,np.repeat(family,list(map(len,idx)))
def predict(X,y,c,i,j,a):
 q,k=X[:,0],X[:,1]
 f=X[:, :[3,X.shape[1]-6,X.shape[1]][a-1]]
 new=revise(f,y,q,i,j)
 old=revise(f,c,k,i[~y[i]],j)
 return new,new+(1-new)*old
