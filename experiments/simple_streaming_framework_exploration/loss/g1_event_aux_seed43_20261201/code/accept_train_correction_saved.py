"""Independent CPU acceptance of newly saved TRAIN scores; no model import."""
from pathlib import Path
import json,hashlib
import numpy as np
root=Path(__file__).resolve().parent.parent;returned=root/'analysis/train_correction_eval_20261201/runtime/returned'
plan=json.loads((root/'code/SPLIT.json').read_text());report={'status':'INDEPENDENT_CPU_TRAIN_CORRECTION_ACCEPTED','population':'valid original previous Prefix=1 AND current Step=0','positive':'current Prefix=0 (correction)','negative':'current Prefix=1 (continuation)','score':'1-r, r=(saved Prefix-saved Step)/(1-saved Step)','new_training':False,'VAL_TEST_replayed':False,'domains':{}}
def auc(y,s):
 order=np.argsort(s,kind='stable');s=s[order];y=y[order];end=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];pos=np.diff(np.r_[0,np.cumsum(y)[end-1]]);neg=np.diff(np.r_[0,end])-pos
 return float(np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/(y.sum()*(len(y)-y.sum())))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for domain in ['Logic','Factuality']:
 rows=[r for r in plan['domains'][domain]['records']if r['split']=='train'];ids=np.asarray([f"{r['sample_id']}:{i}"for r in rows for i in r['retained_original_step_ids']]);y=np.asarray([x for r in rows for x in r['step_hallucination']]);c=np.asarray([x for r in rows for x in r['prefix_hallucination']]);mask=[];unknown=0
 for row in rows:
  lookup=dict(zip(row['retained_original_step_ids'],row['prefix_hallucination']))
  for step,s in zip(row['retained_original_step_ids'],row['step_hallucination']):
   unknown+=int(step>0 and step-1 not in lookup);mask.append(step>0 and lookup.get(step-1,0)==1 and s==0)
 mask=np.asarray(mask,dtype=bool);target=(c[mask]==0).astype(int);out={}
 for case in ['control','aux']:
  path=returned/(domain+'.'+case+'.npz');receipt=json.loads((returned/(domain+'.'+case+'.json')).read_text());assert sha(path)==receipt['prediction_SHA256']
  with np.load(path,allow_pickle=False)as z:
   assert np.array_equal(z['position_id'],ids)and np.array_equal(z['y'],y)and np.array_equal(z['c'],c)and np.array_equal(z['correction_mask'],mask)
   q=z['step'].astype(np.float64);pi=z['prefix'].astype(np.float64);den=1-q[mask];assert np.all(den>0)
   scores=1-(pi[mask]-q[mask])/den;assert np.isfinite(scores).all();value=auc(target,scores);assert abs(value-receipt['AUROC'])<1e-12
   assert np.array_equal(z['probability'][:,0],z['step'])and np.array_equal(z['probability'][:,:2].sum(1),z['prefix'])and np.allclose(z['probability'].sum(1),1,atol=2e-6)
   assert abs(auc(target,1-z['g1'][mask].astype(np.float64))-receipt['isolated_g1_AUROC'])<1e-12
  expected=root/'result'/f'{domain}.json'if case=='aux'else root.parent.parent/'structure/previous_state_conditioned_seed43_20261130/result'/f'{domain}.json';selection=json.loads(expected.read_text())['selection']
  assert all(receipt['selection'][k]==selection[k]for k in ['layer','epoch','checkpoint_sha256']);assert not receipt['new_training']and not receipt['VAL_TEST_replayed'];assert receipt['split_SHA256']==sha(root/'code/SPLIT.json')
  out[case]=dict(AUROC=value,positions=int(mask.sum()),correction=int(target.sum()),continuation=int(len(target)-target.sum()),unknown_previous_labels=unknown,selection={k:selection[k]for k in ['layer','epoch','checkpoint_sha256']},prediction_SHA256=sha(path),isolated_g1_AUROC=receipt['isolated_g1_AUROC'])
 report['domains'][domain]={'configurations':out,'delta_percentage_points':100*(out['aux']['AUROC']-out['control']['AUROC'])}
(root/'result/train_correction_auc.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
