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
 prev=np.concatenate([np.r_[0.,p[i][:-1]]for i in I])
 mass=np.concatenate([np.r_[0.,1-np.cumprod(1-q[i][:-1])]for i in I])
 w=np.maximum(0,mass-prev)
 eta=np.clip(((p-q)/np.maximum(1-q,1e-12)-prev*(1-rho))/np.maximum(w,1e-6),0,1)
 eta[w<1e-6]=0
 lag=lambda v:np.concatenate([np.r_[0.,v[i][:-1]]for i in I])
 contrast=expit(logit(eta)-logit(rho))
 def replay(a,b):
  A=(1-q)*(1-a-b);B=q+(1-q)*mass*b
  out=np.empty_like(p)
  for i in I:
   s=0.
   for t in i:
    s=A[t]*s+B[t];out[t]=s
  return np.maximum(q,out)
 err=np.max(np.abs(replay(rho,eta)-p))
 assert err<.001,err

 peak=np.concatenate([np.maximum.accumulate(prev[i]) for i in I])
 F=lambda x:np.arcsinh(8*x)
 for name,a,b in [('Hold',.5*rho,.5*eta),('Clear',rho,.5*eta)]:
  state=replay(a,b)
  active=lag(state)
  for k,x in [('Recent',F(active)),('Peak',F(peak)),('Carry',F(active*(1-a))),('Relative',F(active)-F(peak))]:
   odds=np.exp(.5*x)
   u=q*odds/(1-q+q*odds)
   yield name+k,u,np.maximum(u,state)
def parts(p,c,y,I):
 prev=np.concatenate([np.r_[False,c[i][:-1]]for i in I])
 history=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]])for i in I])
 u=c&~y&history;r=~c&history
 def part(pos,neg):
  w,n=pair(p[pos],p[neg])
  return [int(pos.sum()),int(neg.sum()),float(100*w/n) if n else None,float(n-w)]
 out={k:part(u,v) for k,v in [('just',r&prev),('continuing',r&~prev)]}
 out['all']=part(c,r)
 # Retrospective trajectory means are not detector inputs.
 # AUC ranks from trajectory offsets only, removing all within-trajectory variation.
 score=np.empty_like(p)
 for i in I:score[i]=p[i].mean()
 a,b=pair(score[u],score[r]);out['retrospective_mean_auc']=float(a/b*100)
 return out
def run(d):
 local=d in ('Math','Multi-hop')
 f=Path(sys.argv[2]) if local else base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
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
 output=dict(parts={'WD':parts(p,c,y,idx)},decomposition=breakdown(q,p,y,c,idx),boundary={},domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 for name,u,v in predict(q.astype(float),p.astype(float),rho,idx):
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['parts'][name]=parts(v,c,y,idx)
  output['boundary'][name]=boundary(v)-boundary(p)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(Path(sys.argv[3]) if local else root/(d+'.json'),output)
run(sys.argv[1])