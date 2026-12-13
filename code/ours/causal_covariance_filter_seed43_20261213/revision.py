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
def moments(rows):
 import hashlib
 output=[]
 for fold in range(3):
  pair=[[[0,0,0,0] for lag in range(17)] for _ in range(4)]
  n=0
  for r in rows:
   if r['split']!='train' or int(hashlib.sha256(r['question_family_id'].encode()).hexdigest(),16)%3!=fold:continue
   n+=1
   y=r['step_hallucination'];c=r['prefix_hallucination']
   assert len(y)==len(c)==len(r['retained_original_step_ids']) and all(0<=u<=v<=1 for u,v in zip(y,c))
   for a,(x,t) in enumerate([(y,y),(c,c),(y,c),(c,y)]):
    for k,m in enumerate(pair[a]):
     for u,v in zip(x,t[k:]):m[2*int(u)+int(v)]+=1
  assert n>0
  output.append([n,pair])
 return output
def covariance(a):
 tab=a.reshape(4,17,2,2).astype(float)
 tab/=tab.sum((2,3),keepdims=True)
 cov=tab[:,:,1,1]-tab[:,:,1,:].sum(-1)*tab[:,:,:,1].sum(-1)
 means=tab[:2,0,1,:].sum(-1)
 lag=np.arange(17)[:,None]-np.arange(17)
 both=np.where(lag>=0,cov[2,abs(lag)],cov[3,abs(lag)])
 m=np.block([[cov[0,abs(lag)],both],[both.T,cov[1,abs(lag)]]])
 sd=np.sqrt(np.diag(m))
 m=m/sd[:,None]/sd[None,:]
 eig,V=np.linalg.eigh(m)
 return (V*eig.clip(0))@V.T,means,sd[[0,17]]
def apply(counts,q,p,I):
 folds=np.stack([np.asarray(a) for n,a in counts])
 S,mu,sd=covariance(folds.sum(0))
 x=(np.stack([q,p],axis=1)-mu)/sd
 idx=np.arange(len(q))
 start=np.repeat([i[0] for i in I],[len(i) for i in I])
 obs=x[np.maximum(start[:,None],idx[:,None]-np.arange(17))].transpose(0,2,1).reshape(len(x),34)
 out={}
 for name in ('Step','Prefix','Joint','Robust'):
  R=np.kron(np.eye(2),(.7 if name=='Robust' else 0.)**abs(np.arange(17)[:,None]-np.arange(17)))
  gains=[];pred=[]
  for j,v in enumerate((q,p)):
   k=17*j
   cols=np.arange(34) if name in ('Joint','Robust') else np.arange(k,k+17)
   def weights(s):
    w=np.zeros(34);w[cols]=np.linalg.solve((s+R)[np.ix_(cols,cols)],s[cols,k])
    return w
   change=[]
   for f in range(3):
    w=weights(covariance(folds.sum(0)-folds[f])[0])
    T=covariance(folds[f])[0]
    change.append(float(.5-(1-2*w@T[:,k]+w@(T+R)@w)))
   gains.append(change)
   if min(change)<=0 or name==('Prefix' if j==0 else 'Step'):pred.append(v);continue
   w=weights(S)
   pred.append((obs@w)*sd[j]+mu[j]*.5)
  u,v=pred
  # Restore comparable score scales on updated channels.
  if u is not q:u=2*u
  if v is not p:v=2*v
  u=u.clip(0,1);v=v.clip(0,1)
  if name=='Step':u=np.minimum(u,v)
  else:v=np.maximum(u,v)
  out[name]=(u,v,gains)
 return out
def run(d):
 local=d in ('Math','Multi-hop')
 f=root/(d+'.npz') if local else base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 pin=cfg['pins'][d]
 assert sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  ids=z['position_id'].astype(str).tolist()
  y,c=z['y'].astype(bool),z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  rho=z['rho'].reshape(-1).astype(float)
 assert len(set(ids))==len(ids)==len(rho) and np.all(~y|c)
 names=[a.rsplit(':',1)[0] for a in ids];steps=np.array([int(a.rsplit(':',1)[1]) for a in ids])
 idx=np.split(np.arange(len(ids)),np.flatnonzero(np.array(names[:-1])!=np.array(names[1:]))+1)
 assert len(set(names))==len(idx) and all(np.all(np.diff(steps[i])>0) for i in idx)
 ref=metrics(q,p,y,c,idx)
 assert max(abs(ref[i]-100*pin['metrics'][k+'_AUROC']) for i,k in [(0,'step'),(3,'prefix')])<.003
 output=dict(domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 if local:
  info=json.loads((root/'moments.json').read_bytes())[d]
  assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==info['digest']
  counts=info['counts']
 else:
  s=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
  assert sha(s)==cfg['split_sha256']
  rows=json.loads(s.read_bytes())['domains'][d]['records']
  assert ids==[r['sample_id']+':'+str(i) for r in rows if r['split']=='val' for i in r['retained_original_step_ids']]
  counts=moments(rows)
 output['mse_gain']={}
 for name,(u,v,gains) in apply(counts,q.astype(float),p.astype(float),idx).items():
  output['mse_gain'][name]=gains
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['val'][name]=metrics(u,v,y,c,idx)
 write(root/(d+'.json'),output)
run(sys.argv[1])