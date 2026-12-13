from pathlib import Path
import time,os,json,hashlib,sys
import numpy as np
root=Path.cwd()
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
def features(q,p,rho):
 A=matrix(q,p)[:,:-6]
 elapsed=np.arange(len(q))
 f=[rho,logit(rho),np.cumsum(q),np.cumsum(p),np.maximum.accumulate(q),np.log1p(elapsed)]
 resolved=np.zeros(len(q));carry=np.zeros(len(q));shock=np.zeros(len(q))
 for j in range(1,len(q)):
  resolved[j]=p[j-1]*rho[j]*(1-q[j])
  carry[j]=p[j-1]*(1-rho[j])*(1-q[j])
  shock[j]=p[j]-q[j]-carry[j]
 f.extend([resolved,carry,shock,np.cumsum(resolved),np.cumsum(shock)])
 for x in [q,rho,p,resolved,shock]:
  for rate in [.1,.5]:
   hist=np.zeros(len(x))
   for j in range(1,len(x)):hist[j]=rate*x[j-1]+(1-rate)*hist[j-1]
   f.extend([hist,x-hist])
 return np.column_stack([A,*f])

def run(d):
 data=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
 assert sha(data)==cfg['split_sha256']
 rows=json.loads(data.read_bytes())['domains'][d]['records']
 tr=base/cfg['cross']/d
 with np.load(tr/'TRAIN_OOF.npz') as z:q,p,rho=z['pred'].T;ids=z['position_id']
 f=base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 assert sha(f)==cfg['pins'][d]['val_prediction_sha256']
 with np.load(f) as z:u=z['probability'][:,0];b=z['probability'][:,:2].sum(1);vr=z['rho'];vid=z['position_id']
 with np.load(base/cfg['prior_ridge']/d/'val.npz') as z:
  assert np.array_equal(z['position_id'],vid)
  step=z['q']
 with np.load(tr/'CF3.npz') as z:
  assert np.array_equal(z['position_id'],vid)
  cf=z['k']
 def load(ids,part):
  rr={i['sample_id']:i for i in rows if i['split']==part}
  k=list(dict.fromkeys(i.rsplit(':',1)[0] for i in ids))
  assert set(k)==set(rr)
  ordered=[rr[i] for i in k]
  assert np.array_equal(ids,[r['sample_id']+':'+str(l) for r in ordered for l in r['retained_original_step_ids']])
  y,c=[np.array([v for r in ordered for v in r[j+'_hallucination']],bool) for j in ['step','prefix']]
  idx=np.split(np.arange(len(ids)),np.cumsum([len(r['retained_original_step_ids']) for r in ordered])[:-1])
  return y,c,idx
 y,c,I=load(ids,'train');Y,C,J=load(vid,'val')
 def feats(q,p,rho,I):
  return np.concatenate([features(q[i],p[i],rho[i]) for i in I])
 X=np.concatenate([feats(q,p,rho,I),feats(u,b,vr,J)])
 assert np.isfinite(X).all()
 Q=np.r_[q,u];P=np.r_[p,b]
 K=np.divide(P-Q,1-Q,out=np.zeros_like(Q),where=Q<1).clip(0,1)
 prior=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 peak=np.concatenate([np.maximum.accumulate(np.r_[0.,b[i][:-1]]) for i in J])
 j=len(q)+np.arange(len(u));i=np.where(prior&~y)[0]
 wt=np.ones(len(X))
 post=revise(X,np.r_[c,np.zeros(len(u))],K,i,j,wt)
 hist=revise(X,np.r_[prior,np.zeros(len(u))],np.full(len(X),.5),np.arange(len(q)),j,wt)
 out=dict(domain=d,control=metrics(u,b,Y,C,J),val={},test='NOT_RUN')
 for name,gate,target in [('B',0,cf),('G1',peak,cf),('G2',peak>=.5,cf),('G3',peak,post),('G4',peak>=.5,post),('G5',hist,post),('G6',hist,cf)]:
  orig=K[j]
  val=logit(orig)+gate*(logit(target)-logit(orig))
  pred=np.where((orig==0)|(orig==1)|(gate==0),orig,1/(1+np.exp(-val)))
  new=step+(1-step)*pred
  assert np.isfinite(new).all() and (new>=step).all()
  out['val'][name]=metrics(step,new,Y,C,J)
  np.savez(root/(d+name+'.npz'),position_id=vid,p=new,q=step)
 write(root/(d+'.json'),out);print('DONE',d,flush=True)
run(sys.argv[1])
