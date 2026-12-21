import control as c,json
script="""from pathlib import Path
import json,numpy as np
r=Path('%s');res={}
for d in ['Logic','Factuality','Science']:
 o=r/d
 if not (o/'tested.json').exists():continue
 wd=r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2'
 with np.load(o/'test.npz') as a,np.load(wd/'test.npz') as b:
  assert np.array_equal(a['position_id'],b['position_id'])
  q=a['step'].flatten();p=b['step'].flatten();m=(p>1e-6)&(p<1-1e-6)&(q>0)&(q<1)
  v=np.log(q[m]/(1-q[m]))-np.log(p[m]/(1-p[m]))
  z=dict(n=int(m.sum()),mean=float(v.mean()),std=float(v.std()),p05_p95=np.quantile(v,[.05,.95]).tolist(),mean_abs_step_change=float(np.abs(q-p).mean()))
  for k,t in [('step','y'),('prefix','c')]:
   y=a[t].flatten();new=a[k].flatten();old=b[k].flatten()
   def rank(s):
    x=np.sort(s[y==0]);return np.searchsorted(x,s[y==1],'left')+np.searchsorted(x,s[y==1],'right')
   z[k+'_pair_gain']=float((rank(new)-rank(old)).sum()/2)
   z[k+'_pairs']=int((y==1).sum())*int((y==0).sum())
  res[d]=z
print(json.dumps(res))
"""%c.RUN
v=json.loads(c.command(0,script))
print(v)
c.write(c.STATE/'offset_stats.json',v)
