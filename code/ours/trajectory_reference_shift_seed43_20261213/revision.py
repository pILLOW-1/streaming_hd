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
 # Conditional active share removes the monotone prior that an error ever occurred.
 carry=np.maximum(p-q,0)
 active=np.zeros_like(q);mean=np.zeros_like(q);quiet=mean.copy();first=mean.copy();recent=mean.copy();mass=mean.copy()
 for i in I:
  prev=np.r_[0.,1-np.cumprod(1-q[i][:-1])]
  mass[i]=prev
  x=np.clip(carry[i]/np.maximum(1e-10,(1-q[i])*prev),0,1)
  w=np.minimum(prev/.2,1.)
  L=logit(x.clip(.01,.99));active[i]=L
  def lag(v):return np.r_[0.,np.cumsum(v)[:-1]]
  mean[i]=lag(w*L)/(4+lag(w))
  u=w*(1-p[i])**2
  quiet[i]=lag(u*L)/(2+lag(u))
  first[i]=np.where(np.arange(len(i))>=2,L[min(1,len(i)-1)]*w[min(1,len(i)-1)],0)
  recent[i]=np.r_[0.,L[:-1]*w[:-1]]
 for name,shift in [('Start',-.5*first),('Center',-.5*mean),('Risk',.5*mean),('Quiet',-.5*quiet),('Shift',.5*(recent-mean)),('Support',.5*recent),('Revise',-.5*mean+.25*(active-recent))]:
  # Exact odds tilt of the existing carry component, preserving Step and total mass.
  x=np.minimum(1,carry/np.maximum((1-q)*mass,1e-12))
  a=np.exp(np.clip(shift,-3,3))
  yield name,q,q+(1-q)*mass*x*a/(1-x+x*a)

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