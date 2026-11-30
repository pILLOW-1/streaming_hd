"""Correction AUROC from existing frozen TEST scores only; no model imports."""
from pathlib import Path
import json,hashlib
import numpy as np
root=Path(__file__).resolve().parent.parent;framework=root.parent.parent
configs={'Previous-state conditioned':framework/'structure/previous_state_conditioned_seed43_20261130','g1 event supervision':root}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 order=np.argsort(s,kind='stable');y=y[order];s=s[order];ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];positive=np.diff(np.r_[0,np.cumsum(y)[ends-1]]);negative=np.diff(np.r_[0,ends])-positive
 return float(np.sum(positive*(np.cumsum(negative)-negative+.5*negative))/(y.sum()*(len(y)-y.sum())))
report={'definition':{'population':'valid immediately previous original Prefix=1 AND current Step=0; TEST only','positive':'correction: current Prefix=0','negative':'continuation: current Prefix=1','score':'1-r; r=(saved Prefix probability - saved Step probability)/(1-saved Step probability), computed float64','scope':'effective conditional r, not isolated g1 branch output','model_inference_repeated':False,'clipping':False},'domains':{}}
for domain in ['Logic','Factuality']:
 rows={};reference=None
 for label,case in configs.items():
  path=case/'runtime/returned'/domain/'SimpleStreaming/test.npz';plan=json.loads((case/'code/SPLIT.json').read_text());records=[r for r in plan['domains'][domain]['records']if r['split']=='test'];mask=[];unknown=0
  for row in records:
   prev=dict(zip(row['retained_original_step_ids'],row['prefix_hallucination']))
   for step,y in zip(row['retained_original_step_ids'],row['step_hallucination']):
    unknown+=int(step>0 and step-1 not in prev);mask.append(step>0 and prev.get(step-1,0)==1 and y==0)
  mask=np.asarray(mask,dtype=bool)
  with np.load(path,allow_pickle=False)as z:
   ids=np.asarray([f"{r['sample_id']}:{i}"for r in records for i in r['retained_original_step_ids']]);assert np.array_equal(ids,z['position_id'])
   y=z['y'];c=z['c'];q=z['step'].astype(np.float64);pi=z['prefix'].astype(np.float64)
   assert np.array_equal(y,np.asarray([x for r in records for x in r['step_hallucination']]))and np.array_equal(c,np.asarray([x for r in records for x in r['prefix_hallucination']]))
   identity=(ids,y,c,mask)
   if reference is None:reference=tuple(x.copy()for x in identity)
   else:assert all(np.array_equal(a,b)for a,b in zip(reference,identity))
   denominator=1-q[mask];undefined=int(np.sum(denominator<=0));assert undefined==0,'Do not invent conditional scores when q=1'
   r=(pi[mask]-q[mask])/denominator;target=(c[mask]==0).astype(int);assert target.min()==0 and target.max()==1 and np.isfinite(r).all()
   result=auc(target,1-r)
   rows[label]={'AUROC':result,'positions':int(mask.sum()),'correction':int(target.sum()),'continuation':int(len(target)-target.sum()),'unknown_previous_labels_all_TEST':unknown,'undefined_conditional_scores':undefined,'r_min':float(r.min()),'r_max':float(r.max()),'source_prediction_SHA256':sha(path),'split_SHA256':sha(case/'code/SPLIT.json')}
 report['domains'][domain]={'configurations':rows,'delta_percentage_points':100*(rows['g1 event supervision']['AUROC']-rows['Previous-state conditioned']['AUROC'])}
out=root/'result/correction_auc.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
