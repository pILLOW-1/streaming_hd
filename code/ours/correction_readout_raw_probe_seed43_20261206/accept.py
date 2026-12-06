"""Independent saved-only probe acceptance. No model inference."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_readout_raw_probe_seed43_20261206');domain=sys.argv[1];out=ROOT/domain
rd=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def expected(part):
 rows=[]
 for r in rd(HERE/'SPLIT.json')['domains'][domain]['records']:
  if r['split']!=part:continue
  prev=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']))
  for i,y,c in zip(r['retained_original_step_ids'],r['step_hallucination'],r['prefix_hallucination']):
   if i>0 and prev.get(i-1,0)==1 and y==0:rows.append((r['sample_id']+':'+str(i),1-c))
 return np.asarray([x for x,y in rows]),np.asarray([y for x,y in rows])
def measure(y,s):
 order=np.argsort(s,kind='stable');z=y[order];v=s[order];end=np.r_[np.flatnonzero(np.diff(v)!=0)+1,len(v)];p=np.diff(np.r_[0,np.cumsum(z)[end-1]]);n=np.diff(np.r_[0,end])-p
 auc=float(np.sum(p*(np.cumsum(n)-n+.5*n))/(z.sum()*(len(z)-z.sum())))
 order=np.argsort(-s,kind='stable');z=y[order];v=s[order];end=np.r_[np.flatnonzero(np.diff(v)!=0)+1,len(v)];tp=np.cumsum(z)[end-1];ap=float(np.sum(np.diff(np.r_[0,tp])/z.sum()*tp/end))
 return dict(AUROC=auc,AP=ap)
def check(path,part,values):
 keys,y=expected(part)
 with np.load(path,allow_pickle=False) as a:
  assert np.array_equal(a['position_id'],keys) and np.array_equal(a['y'],y);s=a['score'];assert np.isfinite(s).all() and np.all((s>=0)&(s<=1));actual=measure(y,s)
  assert all(abs(values[k]-actual[k])<1e-12 for k in actual)
summary={};allrows=[]
for kind in ['last','e','c']:
 candidates=[]
 for layer in range(1,65):
  leaf=out/f'layer_{layer:02d}';done=rd(leaf/'DONE.json');assert done['worker_SHA256'] in [sha(HERE/'worker.py'),sha(HERE/'worker_gpu.py')];v=done['results'][kind];assert v['normalization']=='NONE' and sha(leaf/(kind+'.pt'))==v['checkpoint_SHA256']
  for part in ['train','val']:check(leaf/(kind+'.'+part+'.npz'),part,v[part])
  candidates.append(v);allrows.append(v)
 winner=max(candidates,key=lambda r:(r['val']['AUROC'],r['val']['AP'],-r['layer']));folder=out/kind;comp=rd(folder/'TEST_COMPLETE.json');assert comp['selection']==winner==rd(folder/'FROZEN.json') and (folder/'TEST_STARTED.json').exists() and sha(folder/'test.npz')==comp['prediction_SHA256']
 check(folder/'test.npz','test',comp['test']);summary[kind]=dict(layer=winner['layer'],train=winner['train'],val=winner['val'],test=comp['test'],positions={p:len(expected(p)[0]) for p in ['train','val','test']},correction=comp['correction'],continuation=comp['continuation'],iterations=winner['iterations'],gradient_max_abs=winner['gradient_max_abs'])
report=dict(status='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED',domain=domain,summary=summary,candidate_fits=192,TEST_calls=3,normalization='NONE',source_SHA256=sha(HERE/'worker.py'),split_SHA256=sha(HERE/'SPLIT.json'),iteration_cap_count=sum(v['iterations']>=100 for v in allrows),limits=['No claim all solvers converged','Conditional adjacent recovery task, not all U/R','No prior matching or representation impossibility claim'],time=time.time())
(out/'INDEPENDENT_ACCEPTANCE.json').write_text(json.dumps(report,indent=2));(out/'ALL_LAYERS.json').write_text(json.dumps(allrows,indent=2));print(json.dumps(report))
