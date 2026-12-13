"""Aggregate VAL contrasts from saved predictions only, equal weight per ordered trajectory pair."""
from pathlib import Path
import numpy as np, json,hashlib,sys
from conflict import history
r=Path.cwd()
cfg=json.loads((r/'config.json').read_bytes())
def compare(d):
 record=json.loads((r/(d+'.json')).read_bytes())
 probes=['WD']+cfg['variants']
 A=[];B=[]
 for key in probes:
  sub=r.parent/cfg['base']/d/'CurrentStepFilterWD1e2' if key=='WD' else r/d/key
  f=sub/('layer_%02d'%cfg['layers'][d])/'val.npz'
  pin=record['sha'] if key=='WD' else record['fits'][key]['val_prediction_sha256']
  assert hashlib.sha256(f.read_bytes()).hexdigest()==pin
  with np.load(f) as z:
   if not A:ids=z['position_id'];y=z['y'];c=z['c']
   assert np.array_equal(ids,z['position_id']) and np.array_equal(y,z['y']) and np.array_equal(c,z['c'])
   A.append(z['probability'][:,0]);B.append(z['probability'][:,:2].sum(1))
 names=np.array([s.rsplit(':',1)[0] for s in ids.astype(str)])
 sizes=np.diff(np.r_[0,np.where(names[1:]!=names[:-1])[0]+1,len(ids)])
 y,c,h,l,t,g=history(y,c,sizes).T
 n=len(sizes)
 out={}
 K=[np.divide(b-a,1-a,out=np.zeros_like(b),where=a<1) for a,b in zip(A,B)]
 valid=np.logical_and.reduce([a<1 for a in A])
 for target,pos,neg,values in [('Kappa',(1-y)*c*valid,(1-c)*(l>0)*valid,K)]:
  v=np.flatnonzero(pos);j=np.flatnonzero(neg)[None,:]
  counts=np.zeros((2,n*n));wins=np.zeros((2,len(values),n*n))
  for start in range(0,len(v),128):
   i=v[start:start+128,None]
   ok=(g[i]!=g[j])&(abs(t[i]-t[j])<=np.maximum(2,np.minimum(t[i],t[j])//4))
   ok&=(h[i]<=h[j])&(l[i]<=l[j])
   equal=(h[i]==h[j])&(l[i]==l[j])
   for group,mask in enumerate((ok&equal,ok&~equal)):
    a,b=np.nonzero(mask)
    if not len(a):continue
    a=i[a,0];b=j[0,b];ix=g[a]*n+g[b]
    counts[group]+=np.bincount(ix,minlength=n*n)
    for k,x in enumerate(values):
     wins[group,k]+=np.bincount(ix,(x[a]>x[b])+.5*(x[a]==x[b]),minlength=n*n)
  for i,label in enumerate(['matched','conflict']):
   use=counts[i]>0
   out[target+'_'+label]=dict(ordered_trajectories=int(use.sum()),pairs=int(counts[i].sum()),scores={key:float(100*(w[use]/counts[i,use]).mean()) for key,w in zip(probes,wins[i])} if use.any() else {})
 return out
for dom in sys.argv[1:]:
 f=r/(dom+'.kappa.json')
 if not f.exists():
  tmp=f.with_suffix('.tmp')
  tmp.write_text(json.dumps(compare(dom),allow_nan=False));tmp.replace(f)
