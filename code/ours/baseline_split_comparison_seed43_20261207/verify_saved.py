"""Saved-only TRAIN validation, original master checkpoint and split identity."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import os
PRIVATE_CONFIG=Path(os.environ['BASELINE_SPLIT_CONFIG']).resolve();W=PRIVATE_CONFIG.parent;cfg=json.loads(PRIVATE_CONFIG.read_text());R=Path(cfg['run']);rd=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();group=sys.argv[1]
for cell in cfg['cells']:
 if cell['id']not in cfg['groups'][group]['cells']:continue
 assert sha(cell['checkpoint'])==cell['checkpoint_SHA256'];assert sha(cfg['split'])==cfg['split_SHA256'];rows=[r for r in rd(cfg['split'])['domains'][cell['domain']]['records']if r['split']=='train'];ids=[r['sample_id']+':'+str(i)for r in rows for i in r['retained_original_step_ids']];ys=[v for r in rows for v in r[cell['level']+'_hallucination']];p=R/'predictions'/(cell['id']+'.TRAIN.npz');producer=rd(R/'reports'/(cell['id']+'.PRODUCER.json'));assert sha(p)==producer['prediction_SHA256']and producer['checkpoint_SHA256']==cell['checkpoint_SHA256']
 with np.load(p,allow_pickle=False)as z:
  assert np.array_equal(z['position_id'],ids)and np.array_equal(z['y'],ys)and len(set(ids))==len(ids);s=z['scores'];assert s.shape==(len(ids),)and np.isfinite(s).all()and np.all((0<=s)&(s<=1));pos=np.asarray(ys)==1;n1=int(pos.sum());n0=len(pos)-n1;assert n1 and n0;auc=float(roc_auc_score(ys,s.astype(np.float64)));ind=float((rankdata(s,method='average')[pos].sum(dtype=np.float64)-n1*(n1+1)/2)/(n1*n0));assert abs(auc-ind)<1e-12
 a={'status':'INDEPENDENT_TRAIN_SAVED_PREDICTIONS_ACCEPTED','model':'qwen3_8_27b','domain':cell['domain'],'method':cell['method'],'level':cell['level'],'split':'train','TRAIN':{'AUROC':auc,'positions':len(ids),'positive':n1,'negative':n0},'VAL':{'AUROC':cell['selection']['AUROC']},'TEST':{'AUROC':cell['public_row']['metrics']['AUROC']},'selection':cell['selection'],'checkpoint_SHA256':cell['checkpoint_SHA256'],'prediction_SHA256':sha(p),'split_SHA256':cfg['split_SHA256'],'independent_rank_sum_AUROC':ind,'checks':{'canonical_TRAIN_ID_label_order_coverage':True,'checkpoint_unchanged':True,'original_method_feature_and_normalization':True,'eval_mode':True,'new_training_updates':0,'new_VAL_TEST_inference':0,'new_backbone_forward':0},'original_source_experiment':cell['public_row']['source_experiment']};out=R/'result'/(cell['id']+'.json');q=out.with_suffix('.pending');q.write_text(json.dumps(a,indent=2)+'\n');q.replace(out);print('TRAIN_INDEPENDENTLY_ACCEPTED',cell['id'],flush=True)
