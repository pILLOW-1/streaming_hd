"""Evaluate already saved original Streaming scores on the exact new TEST cohort."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206');plan=json.loads((S/'SPLIT.json').read_text());out={}
for d in ['Logic','Factuality','Science']:
 rows=[r for r in plan['domains'][d]['records']if r['split']=='test'];allids=[];mask=[];ys=[];cs=[]
 for r in rows:
  first=next((j for j,y in enumerate(r['step_hallucination'])if y==1),None)
  for j,i in enumerate(r['retained_original_step_ids']):allids.append(r['sample_id']+':'+str(i));mask.append(first is not None and j>=first);ys.append(r['step_hallucination'][j]);cs.append(r['prefix_hallucination'][j])
 mask=np.array(mask);ys=np.array(ys);cs=np.array(cs)
 for level,target in [('step',ys),('prefix',cs)]:
  key=d+'.'+level;candidates=[Path('/workspace/qwen_relation/results')/name/d/('Streaming_'+level)for name in ['qwen_saplma_streaming_a2_labels_current_random622_20261128','qwen_logic_fact_random622_seed43_20261128']]
  found=None;rejected=[]
  for root in candidates:
   if not(root/'TEST_COMPLETE.json').exists()or not(root/'test.npz').exists():continue
   report=json.loads((root/'TEST_COMPLETE.json').read_text());p=root/'test.npz';digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==report['prediction_sha256']
   with np.load(p,allow_pickle=False)as z:
    ix={v:i for i,v in enumerate(z['position_id'].tolist())};assert len(ix)==len(z['position_id'])
    if set(ix)!=set(allids):rejected.append(dict(source=root.parent.parent.name,reason='Different TEST position identity'));continue
    order=np.array([ix[k]for k in allids])
    if not(np.array_equal(z['y'][order],ys)and np.array_equal(z['c'][order],cs)):rejected.append(dict(source=root.parent.parent.name,reason='Different label identity'));continue
    scores=z[level][order][mask];found=True;break
  if found is None:out[key]=dict(status='REFERENCE_UNAVAILABLE_NO_REPLAY',identity_rejections=rejected);continue
  y=target[mask];assert len(y)==len(scores)and np.isfinite(scores).all();out[key]=dict(status='SAVED_ORIGINAL_PREDICTIONS_RECOMPUTED_SAME_COHORT',AUROC=float(roc_auc_score(y,scores)),AP=float(average_precision_score(y,scores)),positions=len(y),positive=int(y.sum()),negative=int((1-y).sum()),selection=report['selection'],prediction_SHA256=digest,new_model_inference=False,scope='First Step1 inclusive and all subsequent valid positions; all original TEST labels and IDs matched before masking',limits='Original model selected on all-position VAL; masked model selected on masked VAL. Combined training-plus-selection comparison, not isolated training-mask causal attribution.')
result=dict(status='SAVED_REFERENCE_COHORT_COMPARISON',rows=out,new_model_inference=False,new_TEST_calls=0)
(R/'reports/ORIGINAL_SAVED_REFERENCE.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
