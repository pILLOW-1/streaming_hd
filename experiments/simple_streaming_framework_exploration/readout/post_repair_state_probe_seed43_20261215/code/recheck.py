from pathlib import Path
import json,numpy as np,sys,hashlib
from sklearn.metrics import roc_auc_score
root=Path('/workspace/qwen_relation/results/post_repair_state_probe_seed43_20261215')
s=(root/'code/hsr.py').read_text()
LC=json.loads(Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214/config.json').read_text())
for dom in ['Science','Logic','Factuality']:
 OD=root/dom
 if not (OD/'result.json').exists():continue
 layer=LC['layers'][dom]
 res=json.loads((OD/'result.json').read_text())
 assert hashlib.sha256((OD/'val_private.npz').read_bytes()).hexdigest()==res['sha']
 with np.load(OD/'val_private.npz') as f:
    va_ids,vy,vc,z,vs,step_len=[f[k] for k in ['position_id','y','c','z','starts','length']]
 leaf=root.parent/LC['historical_control']/dom/'CurrentStepFilterWD1e2'/f'layer_{layer:02d}'/'val.npz'
 assert hashlib.sha256(leaf.read_bytes()).hexdigest()==LC['pins'][dom][1]
 with np.load(leaf) as f:
    assert np.array_equal(va_ids,f['position_id'])
    wd=f['probability'][:,:2].astype(float).sum(1)
 N=0
 vh=np.zeros(len(vc),bool)
 for i in range(1,len(vc)):vh[i]=not vs[i] and (vh[i-1] or vc[i-1])
 vm=[(np.roll(vc,1)==1)&~vs&(vy==0)]
 def auc(y,s):return round(float(100*roc_auc_score(y,s)),5)
 exec(s[s.index('odds=np.log'):s.index("log(stage='scored'")])
 res.update(wd=auc(vc,wd),state=metric(risk),rows=rows,wd_checked=True)
 (OD/'checked.json').write_text(json.dumps(res))
 print(json.dumps(res))

