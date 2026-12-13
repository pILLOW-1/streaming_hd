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
 # Equal-weight complementary time controls in event-logit space.
 known=((1-q)*w>=.001)
 previous_known=lag(known)>0
 active=known&previous_known
 def gate(v,mask):
  return np.where(mask,expit(logit(v)-lag(logit(v))),.5)
 nonfirst=lag(np.ones_like(q))>0
 gr=gate(rho,nonfirst)
 ge=gate(eta,active)
 gr0=gate(rho,active)
 # Use WD directly if eta is not identifiable. Keep corrected active mass bounded.
 def play(a,b):
  out=np.empty_like(p)
  for i in I:
   z=0.
   for t in i:
    z=q[t]+(1-q[t])*(z*(1-a[t])+(mass[t]-z)*b[t]) if known[t] else p[t]
    out[t]=z
  return out
 assert np.max(np.abs(play(rho,eta)-p))<.001
 for name,g,h in [('Half',.5,.5),('Rise',gr,ge),('Fall',1-gr,1-ge),('Repair',gr,.5),('Return',.5,ge),('Edge',2*abs(gr-.5),2*abs(ge-.5)),('Conflict',gr0*(1-ge)*2,ge*(1-gr0)*2)]:
  yield name,q,play(rho*np.minimum(1,g),eta*np.minimum(1,h))
def audit(p,y,c,I):
 # Positive group: history present, no new Step error. Negative group: recovered.
 prev=np.concatenate([np.r_[False,c[i][:-1]] for i in I])
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 u=h&~y&c;r=h&~c
 out={}
 for i,a in [('persist',u&prev),('return',u&~prev)]:
  for j,b in [('repair',r&prev),('recovered',r&~prev)]:
   win,n=pair(p[a],p[b]);out[i+'_'+j]=[float(win),int(n)]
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
 output=dict(pairs={'WD':audit(p,y,c,idx)},domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 for name,u,v in predict(q.astype(float),p.astype(float),rho,idx):
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['pairs'][name]=audit(v,y,c,idx)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(Path(sys.argv[3]) if local else root/(d+'.json'),output)
run(sys.argv[1])