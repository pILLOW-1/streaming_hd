# Paired post-error decomposition of saved outputs, with no inference.
import json, numpy as np, hashlib
from pathlib import Path
def decompose(r,s,d):
 cfg=json.loads((s/'config.json').read_bytes())
 old=r.parent/cfg['base']/d/'CurrentStepFilterWD1e2'/'test.npz'
 assert hashlib.sha256(old.read_bytes()).hexdigest()==cfg['pins'][d]['test_sha']
 with np.load(old) as z:
  ids,y,c,v=[z[k] for k in ('position_id','y','c','probability')]
 scores={'WD':v[:,:2].sum(1)}
 for a in ('E3','E4'):
  path=r/d/a
  if not (path/'CHECKED.json').exists():return None
  assert hashlib.sha256((path/'test.npz').read_bytes()).hexdigest()==json.loads((path/'CHECKED.json').read_bytes())['sha']
  with np.load(path/'test.npz') as z:
   assert np.array_equal(z['position_id'],ids)
   scores[a]=z['v'][:,1]
 names=np.array([k.rsplit(':',1)[0] for k in ids])
 group=np.cumsum(np.r_[True,names[1:]!=names[:-1]])-1
 assert len(set(names))==group[-1]+1
 prior=np.concatenate([np.maximum.accumulate(np.r_[0,i[:-1]]) for i in np.split(c,np.where(np.diff(group))[0]+1)]).astype(bool)
 R=(c==0)&prior
 N=y==1
 U=(c==1)&~N
 def rank(h,u):
  x=np.sort(h[R]);v=h[u]
  return float((x.searchsorted(v,'left')+x.searchsorted(v,'right')).mean()/(2*len(x)))
 result=dict(share_U=float(U.sum()/c.sum()),U=int(U.sum()),N=int(N.sum()),R=int(R.sum()),priorless_U=int((U&~prior).sum()))
 for a,h in scores.items():
  result[a]=[rank(h,i) for i in [N,U,c==1]]
  assert abs(np.average(result[a][:2],weights=[N.sum(),U.sum()])-result[a][2])<1e-10
 return result
