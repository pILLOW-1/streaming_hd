"""Independently verify saved TRAIN/VAL predictions; never instantiate a model."""
from pathlib import Path
import json,hashlib,time,tarfile
from functools import lru_cache
import numpy as np,torch
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/correction_prefix_wd_simple_adam_seed43_20261206')
rd=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 order=np.argsort(s,kind='stable');v=s[order];z=y[order];end=np.r_[np.flatnonzero(np.diff(v)!=0)+1,len(z)];p=np.diff(np.r_[0,np.cumsum(z)[end-1]]);n=np.diff(np.r_[0,end])-p
 return float(np.sum(p*(np.cumsum(n)-n+.5*n))/(z.sum()*(len(z)-z.sum())))
@lru_cache(None)
def expected(domain,part):
 result={}
 for r in rd(S/'SPLIT.json')['domains'][domain]['records']:
  assert r['split']in ['train','val']
  if r['split']!=part:continue
  prev=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']))
  for i,y,c in zip(r['retained_original_step_ids'],r['step_hallucination'],r['prefix_hallucination']):
   if i>0 and prev.get(i-1,0)==1 and y==0:result[r['sample_id']+':'+str(i)]=1-c
 return result
gate=rd(R/'reports/INPUT_MODEL_GATE.json');assert gate['status']=='PASS' and gate['TEST']is False
cfg=rd(S/'config.json');rows=[];files=[]
for domain,layer in cfg['domains'].items():
 pins=rd(R/domain/'INPUT_PINS.json');assert pins['TEST']is False and pins['layer']==layer and pins['same_position_order_as_previous_e_trial']
 for part in ['train','val']:
  file=R/domain/'features'/(part+'_c.npy');assert file.stat().st_size==pins['pooled_files'][part]['bytes'] and sha(file)==pins['pooled_files'][part]['SHA256']
  bank=np.load(file,mmap_mode='r',allow_pickle=False);assert bank.dtype==np.float32 and bank.shape==(len(expected(domain,part)),5120);bank._mmap.close()
 previous=rd(Path('/workspace/qwen_relation/results/correction_step_learnable_adam_seed43_20261206')/domain/'packed/INDEX.json')
 for arm,wd in cfg['arms'].items():
  folder=R/domain/arm;done=rd(folder/'DONE.json');curve=rd(folder/'CURVE.json');pts=curve['points'];assert done['TEST']is False and 1<=done['epochs']<=100 and len(pts)==done['epochs']+1
  assert done['task']==curve['task']==dict(domain=domain,layer=layer,arm=arm)
  assert [p['iteration']for p in pts]==list(range(done['epochs']+1)) and all(all(np.isfinite(p[k])for k in ['TRAIN_BCE','TRAIN_objective','TRAIN_AUROC','VAL_AUROC','VAL_AP'])for p in pts)
  assert sha(folder/'CURVE.json')==done['curve_SHA256'] and sha(folder/'final.pt')==done['checkpoint_SHA256']
  batch=rd(folder/'BATCH_CURVE.json')['points'];assert len(batch)==done['optimizer_updates']==done['epochs']*((len(expected(domain,'train'))+255)//256)
  assert [b['update']for b in batch]==list(range(1,len(batch)+1)) and sha(folder/'BATCH_CURVE.json')==done['batch_curve_SHA256']
  for epoch in range(1,done['epochs']+1):assert sum(b['positions']for b in batch if b['epoch']==epoch)==len(expected(domain,'train'))
  assert done['best_VAL']==max(pts[1:],key=lambda p:(p['VAL_AUROC'],p['VAL_AP']))
  for prefix,point,statefile in [('',pts[-1],'final.pt'),('best_',done['best_VAL'],'best.pt')]:
   state=torch.load(folder/statefile,map_location='cpu',weights_only=False);assert state['epoch']==point['epoch'] and state['optimizer_updates']==point['optimizer_updates'];m=state['model'];pg=state['optimizer']['param_groups'][0];assert pg['lr']==.001 and pg['weight_decay']==wd and tuple(pg['betas'])==(.9,.999) and pg['eps']==1e-8
   assert all(int(v['step'])==point['optimizer_updates']for v in state['optimizer']['state'].values())
   assert set(m)=={'weight','bias'} and len(pg['params'])==2
   assert tuple(m['weight'].shape)==(1,5120) and tuple(m['bias'].shape)==(1,)
   for part in ['train','val']:
    with np.load(folder/(prefix+part+'.npz'),allow_pickle=False)as z:
     want=expected(domain,part);assert len(z['position_id'])==len(want) and len(set(z['position_id']))==len(want);assert dict(zip(z['position_id'],z['y']))==want and z['position_id'].tolist()==previous['parts'][part]['keys'];assert np.isfinite(z['logit']).all()
     field='TRAIN_AUROC'if part=='train'else'VAL_AUROC';assert abs(auc(z['y'],z['score'])-point[field])<1e-12
     if part=='train':
      loss=float(np.mean(np.logaddexp(0,z['logit'].astype(np.float64))-z['y']*z['logit']));assert abs(loss-point['TRAIN_BCE'])<1e-8
      reg=.5*wd*(m['weight'].double().square().sum()+m['bias'].double().square().sum());assert abs(float(reg)+loss-point['TRAIN_objective'])<2e-6
  rows.append(done|dict(curve_path=str((folder/'CURVE.json').relative_to(R)),TRAIN_positions=len(expected(domain,'train')),VAL_positions=len(expected(domain,'val'))));files.extend([folder/'CURVE.json',folder/'BATCH_CURVE.json'])
assert not list(R.rglob('*test*')) and not list(R.rglob('*TEST*'))
report=dict(status='INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED',tasks=rows,task_count=9,max_epochs=100,patience=10,batch_size=256,weight_decays=list(cfg['arms'].values()),optimizer='Adam',full_batch=False,TEST_evaluations=0,current_TEST_rows=0,gate=gate,time=time.time())
p=R/'reports/INDEPENDENT_ACCEPTANCE.json';p.write_text(json.dumps(report,indent=2));files.append(p);archive=R/'reports/NUMERIC_CURVES.tar.gz'
with tarfile.open(archive,'w:gz')as tar:
 for f in files:tar.add(f,arcname=str(f.relative_to(R)))
(R/'reports/RETURN_MANIFEST.json').write_text(json.dumps(dict(bytes=archive.stat().st_size,SHA256=sha(archive),path=str(archive),numeric_only=True)))
print(json.dumps(dict(status=report['status'],tasks=9,TEST_evaluations=0)))
