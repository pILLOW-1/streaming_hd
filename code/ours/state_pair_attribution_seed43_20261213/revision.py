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
def expit(x):return 1/(1+np.exp(-x))
def logit(x):
 a=x.clip(1e-6,1-1e-6)
 return np.log(a/(1-a))
def breakdown(q,p,y,c,I):
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 r=h&~c
 def stats(x):
  w,n=map(float,x)
  return dict(pairs=int(n),loss=n-w,auc=100*w/n if n else None)
 out={}
 for name,mask in [('New',y),('Carry',c&~y&h),('FirstCarry',c&~y&~h)]:
  total=pair(p[mask],p[r]);same=sum(pair(p[i][mask[i]],p[i][r[i]]) for i in I)
  out[name]=[stats(total),stats(same),stats(total-same)]
 assert sum(v[0]['pairs'] for v in out.values())==c.sum()*r.sum()
 return out
def predict(q,p,rho,I):
 Q=logit(q);L=logit(p)
 adj=np.zeros_like(q);shift=adj.copy();old=adj.copy()
 for i in I:
  a=Q[i[0]];floor=L[i[0]];z=0.;prev=0.
  for j in i:
   adj[j]=z*np.clip(Q[j]-a,-2,2)
   shift[j]=z*np.clip(L[j]-floor,-2,2)
   old[j]=z*(1-q[j])*np.clip(L[j]-prev,-2,2)
   a+=.15*(Q[j]-a)
   floor+= (.04 if L[j]>floor else .35)*(L[j]-floor)
   z=max(z,p[j]);prev=L[j]
 u=expit(Q+.2*adj)
 for k,v in [('Local',L),('Excursion',L+.25*shift),('Boundary',L+.2*old),('Joint',L+.25*shift+.2*old),('Damp',L-.2*old),('Anchor',L-.25*shift),('Quiet',L-.25*shift-.2*old)]:
  x=u if k in ('Local','Joint') else (expit(Q-.2*adj) if k=='Quiet' else q)
  yield k,x,np.maximum(x,expit(v))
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
 prev=np.concatenate([np.r_[False,c[i][:-1]] for i in idx]);m=prev&~c
 def boundary(v):
  x,n=pair(v[c],v[m]);return float(100*x/n)
 output=dict(decomposition=breakdown(q,p,y,c,idx),boundary={},domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 for name,u,v in predict(q.astype(float),p.astype(float),rho,idx):
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['boundary'][name]=boundary(v)-boundary(p)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(root/(d+'.json'),output)
run(sys.argv[1])