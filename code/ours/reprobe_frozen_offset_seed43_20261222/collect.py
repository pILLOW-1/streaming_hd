import control as c,json,sys
from concurrent.futures import ThreadPoolExecutor
def fetch(i):
 if (c.STATE/f'CLOSED_{i}.json').exists():return
 d=['Science','Logic','Factuality'][i]
 code="""from pathlib import Path
import numpy as np,json,hashlib,shutil
r=Path('%s');d='%s';o=r/d;l=Path('/tmp')/r.name/'logs'/'%s.run'
s=l.read_text(errors='replace')
if not (o/'tested.json').exists():
 print(json.dumps(dict(log=s[-450:])));quit()
z=json.loads((o/'tested.json').read_text());f=o/'test.npz'
assert hashlib.sha256(f.read_bytes()).hexdigest()==z['prediction_sha256']
def auc(y,x):
 v=np.sort(x[y==0]);u=x[y==1];return (np.searchsorted(v,u,'left')+np.searchsorted(v,u,'right')).mean()/(2*len(v))
wd=r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2'
for part in ['test','val']:
 if part=='val' and not z['selected']['scale']:continue
 with np.load(o/(part+'.npz')) as a,np.load(wd/('test.npz' if part=='test' else 'layer_'+str(z['layer'])+'/val.npz')) as b:
  assert all(np.array_equal(a[k].flatten(),b[k].flatten()) for k in ['position_id','y','c'])
  q,p,y,t=[a[k].flatten() for k in ['step','prefix','y','c']]
  assert len(set(a['position_id'].flatten()))==len(q) and (q>=0).all() and (p<=1.000001).all() and (p>=q-1e-7).all()
  assert np.allclose([auc(y,q),auc(t,p)],z['test'] if part=='test' else z['selected']['val'],atol=1e-10,rtol=0)
if z['weights']:assert hashlib.sha256((o/'best.pt').read_bytes()).hexdigest()==z['weights']
shutil.copyfile(l,r/'logs'/l.name)
for f in l.parent.parent.joinpath(d).glob('*proof.json'):shutil.copyfile(f,o/f.name)
print(json.dumps(z))
"""%(c.RUN,d,i)
 z=json.loads(c.command(i,code))
 if 'log' in z:print(i,z['log'],flush=True);return
 assert z['domain']==d and all(x>=y for x,y in zip(z['selected']['val'],z['control_val']))
 c.write(c.STATE/(d+'_test.json'),z)
 print(d,z['selected'],z['test'],flush=True)
 c.close(i)
 print('released',d,flush=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,c.SLOTS))
