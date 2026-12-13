import sys
from pathlib import Path
import numpy as np,json
root=Path(sys.argv[1])
cfg=json.loads((Path(__file__).parent/'config.json').read_text())
def auc(s,pos,neg):
 a=s[pos];b=np.sort(s[neg])
 return float((b.searchsorted(a,'left')+b.searchsorted(a,'right')).mean()/2/len(b))
out={}
for dom in cfg['domains']:
 if not (root/dom/'result.json').exists():continue
 out[dom]={}
 for k in ['WD',*cfg['variants']]:
  path=(root.parent/cfg['historical_control']/dom/'CurrentStepFilterWD1e2' if k=='WD' else root/dom/k)
  with np.load(path/'test.npz',allow_pickle=False) as f:
   s=f['probability'][:,:2].sum(1);y=f['y'].astype(bool);z=f['c'].astype(bool)
   iff=f['position_id']
   if k=='WD':
    ids=iff;ty=y;tz=z;hist=[];prev=None
    for key,lab in zip(ids,z):
     sid=str(key).rsplit(':',1)[0]
     if sid!=prev:seen=False
     hist.append(seen);seen=seen or lab;prev=sid
    neg=np.array(hist)&~z
   else:assert np.array_equal(ids,iff) and np.array_equal(ty,y) and np.array_equal(tz,z)
   rate=float(y[z].mean())
   a=auc(s,z&y,neg);b=auc(s,z&~y,neg);post=auc(s,z,neg)
   assert abs(rate*a+(1-rate)*b-post)<1e-10
   out[dom][k]=dict(new_share=rate,new=a,unresolved=b,post=post,n_negative=int(neg.sum()))
print(json.dumps(out))