from pathlib import Path
import json,hashlib,torch,sys,numpy as np
r=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');returned=r/'runtime/returned';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();worker=sha(r/'code/worker.py');reference=sha(r/'code/reader.py');rows=[]
assert sha(returned/'code/worker.py')==worker and sha(returned/'code/reader.py')==reference
versions={sha(r/'code'/w):sha(r/'code'/q)for w,q in [('worker.py','reader.py'),('worker_v2.py','reader_v2.py'),('worker_host.py','reader_host.py'),('worker_cont.py','reader_v2.py')]}
assert all(sha(r/'code'/n)==v for n,v in json.loads((r/'code/SOURCE_FREEZE.json').read_text()).items())
assert all(sha(r/'code'/n)==v for n,v in json.loads((r/'runtime/VECTORIZED_SOURCE_FREEZE.json').read_text()).items())
assert all(sha(r/'code'/n)==v for n,v in json.loads((r/'runtime/HOST_BANK_SOURCE_FREEZE.json').read_text()).items())
for d in (sys.argv[1:]or['Logic','Factuality']):
 root=returned/d/'HaMIStepPreviousState';assert(root/'TEST_STARTED.json').exists()and(root/'TEST_COMPLETE.json').exists()
 for l in range(1,65):
  leaf=root/f'layer_{l:02d}';s=torch.load(leaf/'resume.pt',map_location='cpu',weights_only=False);pins=s['pins'];assert versions[pins[2]['worker_SHA256']]==pins[2]['reader_SHA256'];assert pins[0]['split_sha256']==pins[1]['split_sha256']==sha(r/'code/SPLIT.json')
  assert all(k in s for k in ['model','optimizer','order_rng','torch_rng','cuda_rng','best','epoch'])
  model=torch.load(leaf/'best.pt',map_location='cpu',weights_only=True);assert set(model)=={'scorer.0.weight','scorer.0.bias','scorer.1.weight','scorer.1.bias','scorer.1.running_mean','scorer.1.running_var','scorer.1.num_batches_tracked','scorer.4.weight','scorer.4.bias','conditional_prefix.weight','conditional_prefix.bias','continuation.weight','continuation.bias'}
  assert sum(x.numel()for k,x in model.items()if not any(v in k for v in ['running_mean','running_var','num_batches_tracked']))==1321987;assert all(torch.isfinite(x).all()for x in model.values());done=json.loads((leaf/'DONE.json').read_text());assert done['trained_epochs']==s['epoch']and done['epoch']==s['best']['epoch']
  opt=s['optimizer'];assert len(opt['state'])==10 and len(opt['param_groups'])==1 and opt['param_groups'][0]['lr']==.001 and opt['param_groups'][0]['weight_decay']==.0001
  split_plan=json.loads((r/'code/SPLIT.json').read_text());batch_count=(sum(len(x['retained_original_step_ids'])for x in split_plan['domains'][d]['records']if x['split']=='train')+255)//256
  assert int(model['scorer.1.num_batches_tracked'])==done['epoch']*batch_count and int(s['model']['scorer.1.num_batches_tracked'])==s['epoch']*batch_count
  for state in opt['state'].values():assert set(state)=={'step','exp_avg','exp_avg_sq'}and all(torch.isfinite(v).all()for v in state.values())and state['step']>0
  assert all(int(state['step'])==s['epoch']*batch_count for state in opt['state'].values())
  assert all(v.dtype==torch.uint8 and v.numel()>0 for v in [s['order_rng'],s['torch_rng'],*s['cuda_rng']])
  with np.load(leaf/'val.npz',allow_pickle=False)as z:
   bces=[]
   for k,score in [('y',z['probability'][:,0]),('c',z['probability'][:,:2].sum(1))]:
    value=np.clip(score,1e-15,1-1e-15);pair=np.column_stack([1-value,value]);pair=np.clip(pair,np.finfo(value.dtype).eps,1-np.finfo(value.dtype).eps).astype(np.float64);bces.append(float(np.mean(-np.log(pair[np.arange(len(value)),z[k].astype(int)]))))
   assert abs(float(np.mean(bces))-done['metrics']['mean_BCE'])<1e-12
  rows.append(dict(domain=d,layer=l,epochs=s['epoch'],best_epoch=done['epoch'],worker_SHA256=pins[2]['worker_SHA256'],resume_SHA256=sha(leaf/'resume.pt')))
v=dict(status='PASS_FULL_STATES_SOURCE_ADAM_BN_RNG_AND_VAL_BCE',verified_domains=sorted({x['domain']for x in rows}),verified_candidates=len(rows),implementation_versions=versions,parameters=1321987,candidates=rows,additional_model_inference=False,native_TEST_model_replay_requirement='WAIVED_BY_DIRECT_HUMAN_INSTRUCTION_TEST_ONCE');(r/'result/SOURCE_AND_STATE_ACCEPTANCE.json').write_text(json.dumps(v,indent=2)+'\n');print(v['status'],len(rows))
