import numpy as np,json,sys
from pathlib import Path
def bins(x):
 n=len(x);u=np.linspace(0,n,21);i=u.astype(int)
 cs=np.vstack([np.zeros(x.shape[1]),x.cumsum(axis=0,dtype=float)])
 return np.diff(cs[i]+(u-i)[:,None]*x[i.clip(max=n-1)],axis=0)*20/n
def summarize(root,d,N):
 files=sorted((root/'features'/d).glob('*.npz'));assert len(files)==N
 rows=[[],[]];skipped=[0,0]
 for g,f in enumerate(files):
  with np.load(f) as z:
   ids,y,c,s,v=(z[k] for k in ['original','y','c','span','values'])
  assert len(ids)==len(y)==len(c)==len(s) and np.all(np.diff(ids)>0) and np.all((y>=0)&(y<=c)&(c<=1))
  age=0;ever=False;prev=None
  for t,(a,b) in enumerate(s):
   assert 0<=a<b<=len(v)
   x=v[a:b];cur=bins(x) if np.isfinite(x).all() else None
   if ever and y[t]==0:
    j=1-int(c[t-1])
    if prev is None or cur is None:skipped[j]+=1
    else:
     V=np.vstack([prev,cur,x.mean(0),x.std(0),cur[:4].mean(0)-prev[-4:].mean(0),cur[:4].mean(0)-cur[-4:].mean(0)])
     rows[j].append((g,int(c[t]!=c[t-1]),age,t+1,b-a,V))
   age=age+1 if t and c[t-1]==c[t] else 1
   ever=ever or bool(c[t]);prev=cur
 out=dict(domain=d,n=N,skipped=skipped)
 for name,r in zip(['correction','reentry'],rows):
  G,Y,*controls,V=zip(*r);G=np.array(G);Y=np.array(Y);V=np.stack(V)
  A=np.column_stack([np.ones(len(Y)),Y,np.log(np.array(controls).T)])
  B=np.random.default_rng(43).multinomial(N,np.ones(N)/N,size=1000)
  def sums(X):
   T=np.zeros((N,X.size//len(Y)));np.add.at(T,G,X.reshape(len(Y),-1));return T
  counts=sums(A[:,1:2]);total=sums(A[:,:1]);assert 0<counts.sum()<len(Y)
  stats=dict(n=[int(Y.sum()),int(len(Y)-Y.sum())],trajectories=[len(set(G[Y==k])) for k in (1,0)])
  for k,key in enumerate(['H','S'][:V.shape[-1]]):
   X=V[:,:,k];z=[]
   for b in [1,0]:
    m=(Y==b)[:,None];D=sums(m);T=sums(m*X)
    z.append((T.sum(0)/D.sum(),(B@T)/(B@D).clip(1)))
   def ci(x):return np.percentile(x,[2.5,97.5],axis=0).round(6).tolist()
   xx=sums(A[:,:,None]*A[:,None,:]);xy=sums(A[:,:,None]*X[:,None,-4:])
   def fit(b):return (np.linalg.pinv((b@xx).reshape(-1,5,5))@(b@xy).reshape(-1,5,4))[:,1,:]
   auc=[]
   for x in X[:,-4:].T:
    a=np.sort(x[Y==0]);b=x[Y==1]
    auc.append(float((np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/(2*len(a))))
   stats[key]=dict(event=z[0][0].round(6).tolist(),control=z[1][0].round(6).tolist(),difference_ci=ci(z[0][1]-z[1][1]),adjusted=fit(np.ones((1,N)))[0].round(6).tolist(),adjusted_ci=ci(fit(B)),auc=auc)
  out[name]=stats
 return out
if __name__=='__main__':
 root=Path(sys.argv[1]);d=sys.argv[2];output=root/'reports'/(d+'.summary.json')
 output.parent.mkdir(exist_ok=True,parents=True)
 output.write_text(json.dumps(summarize(root,d,int(sys.argv[3])),allow_nan=False))

