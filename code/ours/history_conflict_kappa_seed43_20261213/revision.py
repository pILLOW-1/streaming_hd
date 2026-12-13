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
 from worker import Inputs,fit,m,ROOT
 assert ROOT==root
 m.setup()
 if d=='Science':
  import source_cache
  source_cache.build(0)
 layer=cfg['layers'][d]
 print('LOAD',d,layer,flush=True)
 inputs=Inputs(d,layer,['train','val'])
 local=d in ('Math','Multi-hop')
 f=Path(sys.argv[2]) if local else base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 pin=cfg['pins'][d]
 assert sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  ids=z['position_id'].astype(str).tolist()
  y,c=z['y'].astype(bool),z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  rho=z['rho'].reshape(-1).astype(float)
 va=inputs.data["val"]
 assert ids==list(va.keys) and np.array_equal(va.y,y) and np.array_equal(va.c,c)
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
 output['fits']={}
 from sklearn.metrics import roc_auc_score
 for name in cfg['variants']:
  fit(d,layer,name,inputs)
  leaf=root/d/name/f'layer_{layer:02d}'
  done=json.loads((leaf/'DONE.json').read_bytes())
  assert done['checkpoint_sha256']==sha(leaf/'best.pt') and done['val_prediction_sha256']==sha(leaf/'val.npz')
  with np.load(leaf/'val.npz') as z:
   assert ids==list(z['position_id']) and np.array_equal(y,z['y']) and np.array_equal(c,z['c'])
   prob=z['probability']
   assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1.) and prob.min()>=0
   u=prob[:,0];v=prob[:,:2].sum(1)
  output['pairs'][name]=audit(v,y,c,idx)
  vals=metrics(u,v,y,c,idx)
  for j,t,score,key in [(0,y,u,'step_AUROC'),(3,c,v,'prefix_AUROC')]:
   assert abs(vals[j]-100*roc_auc_score(t,score))<1e-6 and abs(vals[j]-100*done['metrics'][key])<.003
  output['fits'][name]=done
  output['val'][name]=vals
  print('VERIFIED',name,vals,flush=True)
  write(root/(d+'.partial.json'),output)
 write(root/(d+'.json'),output)
run(sys.argv[1])
