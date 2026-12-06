"""Saved-only numerical curve acceptance; no model construction or TEST access."""
from pathlib import Path
import json,hashlib,time,tarfile
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_probe_pca_seed43_20261206')
rd=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 order=np.argsort(s,kind='stable');v=s[order];z=y[order];end=np.r_[np.flatnonzero(np.diff(v)!=0)+1,len(z)];p=np.diff(np.r_[0,np.cumsum(z)[end-1]]);n=np.diff(np.r_[0,end])-p
 return float(np.sum(p*(np.cumsum(n)-n+.5*n))/(z.sum()*(len(z)-z.sum())))
def expected(domain,part):
 rows=[]
 for r in rd(HERE/'SPLIT.json')['domains'][domain]['records']:
  assert r['split']!='test'
  if r['split']!=part:continue
  prev=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']))
  rows.extend((r['sample_id']+':'+str(i),1-c)for i,y,c in zip(r['retained_original_step_ids'],r['step_hallucination'],r['prefix_hallucination'])if i>0 and prev.get(i-1,0)==1 and y==0)
 return np.asarray([k for k,y in rows]),np.asarray([y for k,y in rows])
tasks=rd(HERE/'config.json')['tasks'];summaries=[];files=[]
assert rd(ROOT/'reports/OPTIMIZER_INPUT_GATE.json')['status']=='PASS'
assert rd(ROOT/'reports/PCA_GATE.json')['status']=='PASS'
assert rd(ROOT/'reports/PCA_REPAIR_BRANCH_GATE.json')['status']=='PASS'
for t in tasks:
 folder=ROOT/t['domain']/f"layer_{t['layer']:02d}"/t['kind']/('dim_'+str(t['dim']));done=rd(folder/'DONE.json');curve=rd(folder/'CURVE.json');points=curve['points'];assert done['task']==t==curve['task'] and done['TEST'] is False and curve['TEST'] is False
 assert sha(folder/'CURVE.json')==done['curve_SHA256'] and sha(folder/'final.pt')==done['checkpoint_SHA256'];assert points[0]['iteration']==0 and len(points)==done['accepted_updates']+1
 assert [r['iteration']for r in points]==list(range(len(points))) and len(points)<=1001
 for row in points:
  assert all(np.isfinite(row[k])for k in ['TRAIN_BCE','TRAIN_objective','VAL_AUROC','VAL_AP']) and 0<=row['VAL_AUROC']<=1
 assert done['PCA']['fit_split']=='train' and done['PCA']['whitening'] is False
 projection=torch.load(folder.parent/'PCA.pt',map_location='cpu',weights_only=False)
 assert projection['fit_split']=='train' and tuple(projection['basis'].shape)==(5120,512) and tuple(projection['mean'].shape)==(1,5120)
 assert hashlib.sha256(projection['basis'].numpy().tobytes()).hexdigest()==done['PCA']['basis_SHA256']
 assert hashlib.sha256(projection['mean'].numpy().tobytes()).hexdigest()==done['PCA']['mean_SHA256']
 model=torch.load(folder/'final.pt',map_location='cpu',weights_only=False)['model'];w=model['weight'].numpy();train_count=None
 for part in ['train','val']:
  keys,y=expected(t['domain'],part)
  if part=='train':assert hashlib.sha256(json.dumps(keys.tolist()).encode()).hexdigest()==done['PCA']['TRAIN_keys_SHA256']
  with np.load(folder/(part+'.npz'),allow_pickle=False)as z:
   assert np.array_equal(z['position_id'],keys) and np.array_equal(z['y'],y) and np.isfinite(z['logit']).all()
   if part=='val':assert abs(auc(y,z['score'])-points[-1]['VAL_AUROC'])<1e-12
   else:
    done['TRAIN_AUROC']=auc(y,z['score']);done['TRAIN_positive']=int(y.sum());done['TRAIN_count']=len(y)
    loss=float(np.mean(np.logaddexp(0,z['logit'].astype(np.float64))-y*z['logit']));assert abs(loss-points[-1]['TRAIN_BCE'])<2e-6;train_count=len(y)
 assert abs(float(.5*np.square(w.astype(np.float64)).sum()/train_count)+points[-1]['TRAIN_BCE']-points[-1]['TRAIN_objective'])<2e-6
 before=[p for p in points if 80<=p['iteration']<=100];tail=points[-min(21,len(points)):]
 summary=dict(**done,VAL_change_80_to_100_pp=None if len(before)<2 else 100*(before[-1]['VAL_AUROC']-before[0]['VAL_AUROC']),VAL_tail20_change_pp=100*(tail[-1]['VAL_AUROC']-tail[0]['VAL_AUROC']),TRAIN_tail20_change=tail[-1]['TRAIN_BCE']-tail[0]['TRAIN_BCE'],curve_path=str((folder/'CURVE.json').relative_to(ROOT)));summaries.append(summary);files.append(folder/'CURVE.json')
assert not list(ROOT.rglob('*test*')) and not list(ROOT.rglob('*TEST*'))
report=dict(status='INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED',tasks=summaries,task_count=27,TEST_evaluations=0,current_TEST_rows=0,normalization='No scaling/whitening; TRAIN mean centered PCA',max_iter=1000,max_eval=1250,time=time.time(),gate=rd(ROOT/'reports/OPTIMIZER_INPUT_GATE.json'),PCA_gate=rd(ROOT/'reports/PCA_GATE.json'),PCA_repair_gate=rd(ROOT/'reports/PCA_REPAIR_BRANCH_GATE.json'))
out=ROOT/'reports/INDEPENDENT_ACCEPTANCE.json';out.write_text(json.dumps(report,indent=2));files.append(out)
archive=ROOT/'reports/NUMERIC_CURVES.tar.gz'
with tarfile.open(archive,'w:gz')as tar:
 for file in files:tar.add(file,arcname=str(file.relative_to(ROOT)))
(ROOT/'reports/RETURN_MANIFEST.json').write_text(json.dumps(dict(bytes=archive.stat().st_size,SHA256=sha(archive),path=str(archive),numeric_only=True)))
print(json.dumps(report))
