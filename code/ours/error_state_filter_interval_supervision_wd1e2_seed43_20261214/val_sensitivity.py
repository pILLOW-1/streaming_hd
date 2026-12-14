"""Read only saved validation arrays. Provide the RunPod result directory as argv[1]."""
import sys
root=sys.argv[1]

from pathlib import Path
import numpy as np,json,hashlib
out={}
for d in ['Logic','Factuality','Science']:
 b=Path(root)/d/'Interval'
 f=b/'FROZEN.json'
 if not f.is_file():continue
 meta=json.loads(f.read_text());p=b/('layer_%02d'%meta['layer'])/'val.npz'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['val_prediction_sha256']
 with np.load(p,allow_pickle=False) as z:
  ids=np.array([k.rsplit(':',1)[0] for k in z['position_id'].astype(str)])
  q=z['probability'][:,0];rho=z['rho'].astype(float);eta=z['eta'].astype(float);y=z['c']
  assert (ids[1:]!=ids[:-1]).sum()+1==len(set(ids))
  seen=np.zeros(len(ids),bool)
  for i in range(len(ids)):seen[i]=bool(y[i]) or (i>0 and ids[i]==ids[i-1] and seen[i-1])
  a=(1-q)*(1-rho-eta)
  v={}
  for k in [1,2,4,8,16,32]:
   valid=seen[:-k] & (ids[:-k]==ids[k:])
   D=np.lib.stride_tricks.sliding_window_view(a[1:],k).prod(1)[valid]
   v[k]=[len(D),float(np.mean(np.abs(D))),float(np.mean(D))]
  out[d]=dict(layer=meta['layer'],epoch=meta['epoch'],val_sha=meta['val_prediction_sha256'],stats=v)
print(json.dumps(out))

