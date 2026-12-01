"""Independent NumPy acceptance of every probe and the once-only selected TEST."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;ret=ROOT/'runtime/returned';plan=json.loads((ROOT/'code/SPLIT.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 order=np.argsort(s,kind='stable');y=y[order];s=s[order];end=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];p=np.diff(np.r_[0,np.cumsum(y)[end-1]]);n=np.diff(np.r_[0,end])-p
 return float(np.sum(p*(np.cumsum(n)-n+.5*n))/(y.sum()*(len(y)-y.sum())))
def ap(y,s):
 order=np.argsort(-s,kind='stable');y=y[order];s=s[order];end=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];tp=np.cumsum(y)[end-1]
 return float(np.sum(np.diff(np.r_[0,tp])/y.sum()*tp/end))
def expected(domain,part):
 values=[]
 for row in plan['domains'][domain]['records']:
  if row['split']!=part:continue
  prev=dict(zip(row['retained_original_step_ids'],row['prefix_hallucination']))
  for step,y,c in zip(row['retained_original_step_ids'],row['step_hallucination'],row['prefix_hallucination']):
   if step>0 and prev.get(step-1,0)==1 and y==0:values.append((row['sample_id']+':'+str(step),1-c))
 return np.asarray([x for x,y in values]),np.asarray([y for x,y in values])
summary={};allrows=[];deadline=datetime.datetime.fromisoformat('2026-12-01T11:20:41+11:00');finished=[]
for domain in ['Logic','Factuality']:
 candidates={'e':[],'c':[]};summary[domain]={}
 for layer in range(1,65):
  leaf=ret/domain/f'layer_{layer:02d}';row=json.loads((leaf/'DONE.json').read_text());assert row['worker_SHA256']==sha(ROOT/'code/worker.py')
  for kind in ['e','c']:
   r=row['results'][kind];assert sha(leaf/(kind+'.pt'))==r['checkpoint_SHA256']
   for part in ['train','val']:
    keys,y=expected(domain,part)
    with np.load(leaf/(kind+'.'+part+'.npz'),allow_pickle=False)as z:
     assert np.array_equal(z['position_id'],keys)and np.array_equal(z['y'],y);score=z['score'];assert np.isfinite(score).all()and score.min()>=0 and score.max()<=1
     assert abs(auc(y,score)-r[part]['AUROC'])<1e-12 and abs(ap(y,score)-r[part]['AP'])<1e-12
   candidates[kind].append(r);allrows.append(dict(domain=domain,**r))
 for kind in ['e','c']:
  winner=max(candidates[kind],key=lambda r:(r['val']['AUROC'],r['val']['AP'],-r['layer']));folder=ret/domain/kind;completion=json.loads((folder/'TEST_COMPLETE.json').read_text());frozen=json.loads((folder/'FROZEN.json').read_text());assert completion['selection']==winner==frozen;assert(folder/'TEST_STARTED.json').exists();assert sha(folder/'test.npz')==completion['prediction_SHA256'];keys,y=expected(domain,'test')
  with np.load(folder/'test.npz',allow_pickle=False)as z:
   assert np.array_equal(z['position_id'],keys)and np.array_equal(z['y'],y);assert abs(auc(y,z['score'])-completion['test']['AUROC'])<1e-12 and abs(ap(y,z['score'])-completion['test']['AP'])<1e-12
  summary[domain][kind]=dict(layer=winner['layer'],train=winner['train'],val=winner['val'],test=completion['test'],iterations=winner['iterations'],gradient_max_abs=winner['gradient_max_abs'],positions={p:len(expected(domain,p)[0])for p in ['train','val','test']});finished.append(datetime.datetime.fromtimestamp((folder/'TEST_COMPLETE.json').stat().st_mtime,deadline.tzinfo))
out=ROOT/'result';out.mkdir(exist_ok=True);report=dict(status='INDEPENDENT_CPU_ACCEPTED',task='Correction vs continuation on valid previous original Prefix1/currentStep0',positive='correction Prefix0',selection='VAL AUROC then AP then lower layer; same selected checkpoint on all splits',domains=summary,candidate_probe_fits=256,frozen_TEST_calls=4,deadline_sydney=deadline.isoformat(),TEST_finished_sydney=[x.isoformat()for x in finished],fit_and_TEST_within_ten_minutes=all(x<=deadline for x in finished),max_iteration_reached_count=sum(r['iterations']>=100 for r in allrows),solver_budget='100 LBFGS iterations; do not imply full convergence',model_replay=False,source_worker_SHA256=sha(ROOT/'code/worker.py'))
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');(out/'all_layers.json').write_text(json.dumps(allrows,indent=2)+'\n')
text='# Correction/continuation linear probes\n\nTRAIN-fitted feature scaling and L2 C1 logistic regression;100 LBFGS iterations. All64 layers/input/domain audited; four VAL-selected frozen heads each evaluated on TEST once. No original detector retraining or TEST-based selection.\n\n'
for part in ['train','val','test']:
 text+='## '+part.upper()+' AUROC (%)\n\n| Configuration | Math | Science | Logic | Multi-hop | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 for kind in ['e','c']:text+='| '+kind+'_t linear probe | | | '+f"{summary['Logic'][kind][part]['AUROC']*100:.2f}"+' | | '+f"{summary['Factuality'][kind][part]['AUROC']*100:.2f}"+' |\n'
 text+='\n'
text+='Selected layers: '+json.dumps({d:{k:v['layer']for k,v in rows.items()}for d,rows in summary.items()})+'.\n\nFits reaching the iteration cap: '+str(report['max_iteration_reached_count'])+'/256; results describe this fixed solver budget, not a proof of intrinsic linear inseparability or a mechanism conclusion.\n'
(out/'RESULTS.md').write_text(text);(out/'index.json').write_text(json.dumps(dict(status='COMPLETE_INDEPENDENT_CPU_ACCEPTED',task='correction_vs_continuation_linear_probe',entries=[dict(file=n,SHA256=sha(out/n))for n in ['summary.json','all_layers.json','RESULTS.md']],TEST_calls=4,training_framework_unchanged=True),indent=2)+'\n');cfg=json.loads((ROOT/'config.json').read_text());cfg['status']='COMPLETE_INDEPENDENT_CPU_ACCEPTED';(ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');readme=(ROOT/'README.md').read_text();(ROOT/'README.md').write_text(readme.replace('Status: PREPARING.','Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED.')+'\n\n'+text);print(json.dumps(report))
