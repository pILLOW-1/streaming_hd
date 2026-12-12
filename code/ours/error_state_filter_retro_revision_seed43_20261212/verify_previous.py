from pathlib import Path
import torch, numpy as np,json,sys,hashlib
from sklearn.metrics import roc_auc_score
root=Path(sys.argv[1])
dom=sys.argv[2]
f=root.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/dom/'CurrentStepFilterWD1e2'
frozen=json.loads((f/'FROZEN.json').read_text())
path=f/('layer_%02d'%frozen['layer'])/'val.npz'
assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['val_prediction_sha256']
a=np.load(path,allow_pickle=False)
keys=a['position_id']
y,c=a['y'].astype(bool),a['c'].astype(bool)
sid=np.array([v.rsplit(':',1)[0] for v in keys])
same=np.r_[False,sid[:-1]==sid[1:]]
prev=same&np.roll(c,1)
p=a['probability'][:,:2].astype(float).sum(1)
res={}
for j in range(5):
 if j==0:b=np.roll(p,1)
 else:
    obj=torch.load(root/(dom+'E'+str(j)+'.best.pt'),map_location='cpu',weights_only=False)
    assert np.array_equal(obj['keys'],keys) and np.array_equal(obj['y'],y) and np.array_equal(obj['c'],c)
    b=obj['pred'][0]
 def ll(mask):
    return float(-np.log(np.where(prev,b,1-b).clip(1e-10,1)[mask]).mean())
 res['E'+str(j)]=dict(auc=100*float(roc_auc_score(prev[same],b[same])),nll=ll(same),correction_nll=ll(prev&~c&~y),stay_nll=ll(prev&c&~y),clean_nll=ll(same&~prev))
print(json.dumps(res,allow_nan=False))
