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
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  rho=z['rho'].astype(float).ravel()
 assert len(keys)==len(set(keys))==len(p) and np.all(~y|c)
 for x,z,k in [(q,y,'step'),(p,c,'prefix')]:
  assert abs(auc(x,z)-pin['metrics'][k+'_AUROC'])<3e-5
 names,steps=zip(*(s.rsplit(':',1) for s in keys));steps=np.array(steps,int)
 seq=np.split(np.arange(len(p)),np.flatnonzero(np.array(names[1:])!=np.array(names[:-1]))+1)
 assert len(set(names))==len(seq) and all((np.diff(steps[ii])>0).all() for ii in seq)
 lag=lambda x:np.concatenate([np.r_[0,x[ii][:-1]] for ii in seq])
 prev=lag(p);M=lag(np.concatenate([1-np.cumprod(1-q[ii]) for ii in seq]))
 den=(1-q)*(M-prev);ok=den>=.001
 eta=np.zeros_like(p);eta[ok]=((p-q-(1-q)*prev*(1-rho))[ok]/den[ok])
 assert np.all((eta[ok]>-.002)&(eta[ok]<1.002))
 eta=np.clip(eta,0,1)
 err=np.abs(p-q-(1-q)*(prev*(1-rho)+(M-prev)*eta))
 assert err[ok].max()<3e-6
 # Match at each horizon, weights proportional to the smaller arm in each stratum.
 anchors=[]
 for g,ii in enumerate(seq):
  age=acc=0
  for j,t in enumerate(ii):
   if age and not y[t]:
    anchors.append((g,t,int(ii[-1]),age,acc,j))
   age=age+1 if c[t] else 0
   acc+=int(c[t])
 g,t,end,age,acc,j=np.array(anchors).T
 label=c[t];live=np.ones(len(t),bool)
 # Exact short durations; coarsen duration, prior exposure and position on log2 scale.
 bucket=lambda x:np.floor(np.log2(x)).astype(int)
 strata=np.where(age<=4,age,4+bucket(age))*10000+bucket(acc)*100+bucket(j)
 a=label.astype(float);b=1-a
 out=[]
 fixed=(t+10<=end)
 for h in range(1,11):
  ix=np.minimum(t+h,end);fixed&=(c[ix]==label)&~y[ix]&ok[ix]
 for k in range(33):
  ix=np.minimum(t+k,end)
  if k:
   live&=(t+k<=end)&(c[ix]==label)&~y[ix]
   step=lambda v:q[ix]+(1-q[ix])*(v*(1-rho[ix])+(1-v)*eta[ix])
   a,b=step(a),step(b)
  if k not in [0,1,2,3,4,5,8,10,16,20,32]:continue
  valid=live.copy()
  # Recompute admissibility across all intervening positions.
  for h in range(1,k+1):valid&=ok[np.minimum(t+h,end)]
  for cohort in ([v for v in [0,2,10] if not v or k<=v]):
   if cohort==10:valid&=fixed
   if cohort==2:
    valid&=t+2<=end
    for offset in [1,2]:
     ii=np.minimum(t+offset,end);valid&=(c[ii]==label)&~y[ii]&ok[ii]
   u=np.flatnonzero(valid&label);r=np.flatnonzero(valid&~label)
   z=np.intersect1d(strata[u],strata[r])
   scores=[p[ix],a,b,abs(a-b),1-rho[ix],p[t],(a-b)*(2*label.astype(int)-1),((a-b)*(2*label.astype(int)-1)<0).astype(float)]
   groups=[]
   for key in z:
    l=u[strata[u]==key];m=r[strata[r]==key]
    row=[min(len(l),len(m)),len(l),len(m)]
    for sc in scores:
     row.extend([sc[l].mean(),sc[m].mean()])
    for sc in [scores[0],scores[1],scores[4]]:
     neg=np.sort(sc[m]);row.append((neg.searchsorted(sc[l],'left')+neg.searchsorted(sc[l],'right')).mean()*.5/len(m))
    groups.append(row)
   if not groups:continue
   v=np.array(groups);means=np.average(v[:,3:],axis=0,weights=v[:,0]);x=means[:-3].reshape(-1,2)
   gap=x[:,0]-x[:,1]
   assert k or (gap[1]==1 and gap[2]==-1)
   out.append([cohort,k,int(v[:,0].sum()),int(v[:,1].sum()),int(v[:,2].sum()),int(live.sum()),int(valid.sum()),*map(float,[gap[0],gap[1],gap[2],x[3].mean(),gap[5],*means[-3:],x[6].mean(),x[7].mean(),x[0,0],x[0,1]])])
 return dict(domain=d,sha=pin['val_prediction_sha256'],n=len(p),trajectories=len(seq),max_reconstruction_error=float(err[ok].max()),rows=out)
