"""Saved-only independent acceptance; never creates a detector or replays inference."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206');domain,level=sys.argv[1:3];b=R/domain/level
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
plan=read(S/'SPLIT.json');expected={}
for part in ['train','val','test']:
 ids=[];ys=[];cs=[]
 for r in plan['domains'][domain]['records']:
  if r['split']!=part:continue
  first=next((j for j,y in enumerate(r['step_hallucination'])if y==1),None)
  if first is None:continue
  for j in range(first,len(r['retained_original_step_ids'])):ids.append(r['sample_id']+':'+str(r['retained_original_step_ids'][j]));ys.append(r['step_hallucination'][j]);cs.append(r['prefix_hallucination'][j])
 expected[part]=dict(ids=ids,y=np.array(ys if level=='step'else cs))
assert not{v.rsplit(':',1)[0]for v in expected['train']['ids']}&{v.rsplit(':',1)[0]for v in expected['val']['ids']}
candidates=[]
for l in range(1,65):
 p=b/f'layer_{l:02d}';done=read(p/'DONE.json');assert done['split_SHA256']==sha(S/'SPLIT.json')
 with np.load(p/'selected_val.npz',allow_pickle=False)as z:
  assert z['position_id'].tolist()==expected['val']['ids'];np.testing.assert_array_equal(z['y'],expected['val']['y']);assert np.isfinite(z['scores']).all();auc=float(roc_auc_score(z['y'],z['scores']));ap=float(average_precision_score(z['y'],z['scores']))
 assert abs(auc-done['AUROC'])<1e-12 and abs(ap-done['AP'])<1e-12
 for v in done['tied_candidates']:
  assert sha(p/v['path'])==v['checkpoint_sha256'];candidates.append(dict(v,path=p.name+'/'+v['path']))
f=read(b/'FROZEN.json');rank=max((v['AUROC'],v['AP'])for v in candidates);winners=[v for v in candidates if(v['AUROC'],v['AP'])==rank];assert len(winners)==1 and f['path']==winners[0]['path']
x=read(b/'TEST_COMPLETE.json');assert x['TEST_calls']==1 and sha(b/'test.npz')==x['prediction_SHA256'] and sha(b/f['path'])==f['checkpoint_sha256']
with np.load(b/'test.npz',allow_pickle=False)as z:
 assert z['position_id'].tolist()==expected['test']['ids'];assert len(set(z['position_id']))==len(z['position_id']);np.testing.assert_array_equal(z['y'],expected['test']['y']);assert np.isfinite(z['scores']).all();metrics=dict(AUROC=float(roc_auc_score(z['y'],z['scores'])),AP=float(average_precision_score(z['y'],z['scores'])),positions=len(z['y']),positive=int(z['y'].sum()),negative=int((1-z['y']).sum()))
for k in ['AUROC','AP']:assert abs(metrics[k]-x['metrics'][k])<1e-12
value=dict(status='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED',domain=domain,level=level,selection=f,metrics=metrics,cohort_counts={p:dict(positions=len(v['ids']),positive=int(v['y'].sum()))for p,v in expected.items()},candidate_layers=64,TEST_calls=1,extra_model_replay='WAIVED_BY_DIRECT_HUMAN',prediction_SHA256=x['prediction_SHA256'],split_SHA256=sha(S/'SPLIT.json'))
(b/'INDEPENDENT_ACCEPTANCE.json').write_text(json.dumps(value,indent=2));(R/'reports'/(domain+'.'+level+'.json')).write_text(json.dumps(value,indent=2));print(json.dumps(value))
