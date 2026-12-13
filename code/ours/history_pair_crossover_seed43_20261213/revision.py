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
 state=replay(.5*rho,.5*eta)
 h=F(peak)
 now=F(p)
 update=np.maximum(0,now-h)
 for name,x in [('Past',h),('Reverse',-h),('Inclusive',h+update),('Record',update),('Saturated',h*np.exp(-h)),('Local',now),('Limited',np.minimum(h,now)),('Rebound',np.maximum(0,now-F(prev)))]:
  odds=np.exp(.5*x)
  u=q*odds/(1-q+q*odds)
  yield name,u,np.maximum(u,state)
def partition(s,target,c,I):
 hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 full=pair(s[target],s[~target]);out=[]
 for a in [False,True]:
  for b in [False,True]:
   pos=target&(hist==a);neg=~target&(hist==b)
   tot=pair(s[pos],s[neg])
   same=sum((pair(s[i][pos[i]],s[i][neg[i]]) for i in I),np.zeros(2))
   out.append([int(tot[1]),float(tot[0]),int(same[1]),float(same[0])])
 assert np.allclose(np.sum(out,axis=0)[:2],full[::-1],atol=0,rtol=0)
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
 output=dict(pairs={'WD':partition(q,y,c,idx)},domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 for name,u,v in predict(q.astype(float),p.astype(float),rho,idx):
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['pairs'][name]=partition(u,y,c,idx)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(Path(sys.argv[3]) if local else root/(d+'.json'),output)
run(sys.argv[1])