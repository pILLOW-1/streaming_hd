from pathlib import Path
import numpy as np,json,hashlib
def audit(out,f):
 res=json.loads((out/'result.json').read_text())
 assert hashlib.sha256((out/'events.npz').read_bytes()).hexdigest()==res['sha']
 with np.load(out/'events.npz') as z,np.load(f) as ar:
  ids=ar['position_id'];y=ar['y'];c=ar['c'];v=z['prob']
  assert (ids==z['position_id']).all() and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
  assert res['n']==len(ids)==len(set(ids))
  wd=ar['prefix']
 h=False;seen=False;last=None;prior=0;fr=[];pred=[];noentry=0
 for key,new,cur,(_,rho,eta) in zip(ids,y,c,v):
  key=key.rsplit(':',1)[0]
  if key!=last:prior=0;h=False;seen=False;last=key
  fr.append(h);h=h or bool(cur);seen=seen or bool(new)
  if new:prior=1.
  elif seen:prior=(1-rho)*prior+eta*(1-prior)
  else:noentry+=int(cur)
  pred.append(prior)
 def roc(pos,neg):
  neg=np.sort(neg)
  return float(50*(neg.searchsorted(pos,side='left')+neg.searchsorted(pos,side='right')).mean()/len(neg))
 fr=np.array(fr)
 for a,name in [(np.array(pred),'oracle'),(wd,'baseline')]:
  stats=[roc(a[c==1],a[(c==0)&t]) for t in (True,~fr,fr)]
  assert np.allclose(stats,res[name],atol=1e-6,rtol=0),(stats,res[name])
 res['without_step_before_or_at_positive']=noentry
 res['saved_only_check']=True
 print(json.dumps(res))

