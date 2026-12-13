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
def domain(d):
 path=base/cfg['prior']/'SPLIT.json'
 if not path.exists():path=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
 assert sha(path)==cfg['split_sha256']
 rows=json.loads(path.read_bytes())['domains'][d]['records']
 train={i['sample_id']:i for i in rows if i['split']=='train'}
 blocks=[];results={}
 for seed in cfg['seeds']:
  src=base/cfg['audit']/(d+str(seed)+'base.audit.npz')
  with np.load(src,allow_pickle=False) as z:X,y,c,idx,fam=pack(z,train)
  held=np.random.default_rng(seed).permutation(sorted({i['question_family_id'] for i in train.values()}))
  assert set(fam)==set(held[int(.8*len(held)):])
  blocks.append((X,y,c));part=np.array([int(hashlib.sha256(f.encode()).hexdigest(),16)%3 for f in fam])
  scores=[metrics(X[:,0],X[:,2],y,c,idx)]
  for a in range(1,4):
   q,p=np.full((2,len(y)),np.nan)
   for k in range(3):
    i=np.where(part!=k)[0];j=np.where(part==k)[0]
    assert not set(fam[i])&set(fam[j])
    q[j],p[j]=predict(X,y,c,i,j,a)
   assert np.isfinite(q+p).all() and (q<=p).all()
   scores.append(metrics(q,p,y,c,idx))
  results[seed]=scores
  print(d,seed,np.round(np.array(scores)[1:]-scores[0],2).tolist(),flush=True)
 avg=np.mean(list(results.values()),0);delta=avg-avg[0]
 keep=[i for i in (1,2,3) if min(delta[i,-2:])>0]
 out=dict(train=results,avg_delta=delta.tolist(),eligible=keep)
 if keep:
  val={i['sample_id']:i for i in rows if i['split']=='val'}
  b=cfg['pins'][d]
  f=base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%b['layer'])/'val.npz'
  assert sha(f)==b['val_prediction_sha256']
  with np.load(f,allow_pickle=False) as z:V,Y,C,I,_=pack(z,val)
  assert not {i['question_family_id'] for i in train.values()} & {i['question_family_id'] for i in val.values()}
  X,y,c=map(np.concatenate,zip(*blocks))
  i=np.arange(len(y));j=np.arange(len(V))+len(y)
  X=np.concatenate([X,V]);y=np.r_[y,np.zeros(len(V),bool)];c=np.r_[c,np.zeros(len(V),bool)]
  out['val']={0:metrics(V[:,0],V[:,2],Y,C,I)}
  for a in keep:
   q,p=predict(X,y,c,i,j,a)
   out['val'][a]=metrics(q,p,Y,C,I)
   np.savez(root/f'{d}.T{a}.val.npz',q=q,p=p)
  print('VAL',d,out['val'],flush=True)
 write(root/(d+'.json'),out)
if __name__=='__main__':domain(sys.argv[1])

