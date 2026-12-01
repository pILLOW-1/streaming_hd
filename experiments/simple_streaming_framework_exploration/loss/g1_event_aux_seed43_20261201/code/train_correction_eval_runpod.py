"""Authorized frozen-checkpoint TRAIN forward only; no optimizer or VAL/TEST."""
from pathlib import Path
import sys,json,hashlib,importlib.util,time
import numpy as np
import torch
BASE=Path('/workspace/qwen_relation/results')
METHOD=BASE/'simple_streaming_g1_event_aux_seed43_20261201'
CONTROL=BASE/'simple_streaming_previous_state_seed43_20261130'
OUT=METHOD/'train_correction_eval_20261201';OUT.mkdir(exist_ok=True)
assert hashlib.sha256((METHOD/'code/worker.py').read_bytes()).hexdigest()=='a194023e3902ae03b685434d4afa4fbeb34c673f7000fc68e490106581b3f8aa'
assert (METHOD/'code/SPLIT.json').read_bytes()==(CONTROL/'code/SPLIT.json').read_bytes()
spec=importlib.util.spec_from_file_location('frozen_g1_method',METHOD/'code/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 order=np.argsort(s,kind='stable');y=y[order];s=s[order];ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];p=np.diff(np.r_[0,np.cumsum(y)[ends-1]]);n=np.diff(np.r_[0,ends])-p
 return float(np.sum(p*(np.cumsum(n)-n+.5*n))/(y.sum()*(len(y)-y.sum())))
group=sys.argv[1];assert group in ['Logic_control','Logic_aux','Factuality']
cases=[('control',CONTROL,'Logic')]if group=='Logic_control'else [('aux',METHOD,'Logic')]if group=='Logic_aux'else [('control',CONTROL,'Factuality'),('aux',METHOD,'Factuality')]
w.m.setup();domain=cases[0][2];selections=[json.loads((case/domain/'SimpleStreaming/FROZEN.json').read_text())for _,case,_ in cases];assert len({v['layer']for v in selections})==1
layer=selections[0]['layer'];data,x,proof=w.features(domain,['train'],layer);dataset=data['train'];x=x['train'];mask,unknown=w.event_mask(dataset.records);target=(dataset.c[mask]==0).astype(int)
assert (int(mask.sum()),int(target.sum()))==((3479,644)if domain=='Logic'else(5098,356))
for (label,case,domain),selected in zip(cases,selections):
 path=OUT/(domain+'.'+label+'.npz');receipt=OUT/(domain+'.'+label+'.json');assert not path.exists()and not receipt.exists(),'Do not duplicate completed TRAIN evaluation'
 checkpoint=case/domain/'SimpleStreaming'/selected['path'];assert sha(checkpoint)==selected['checkpoint_sha256']
 net=w.Heads().cuda();net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));net.eval()
 started=time.time()
 with torch.inference_mode():
  lp=net.forward_positions(x);p=lp.exp().cpu().numpy()
  direct_r=(lp[:,1]-torch.logaddexp(lp[:,1],lp[:,2])).exp().cpu().numpy()
  g1=net.continuation(x[1][x[2]]).flatten().sigmoid().cpu().numpy()
 q=p[:,0];pi=p[:,:2].sum(1);denom=1-q[mask].astype(np.float64);assert np.all(denom>0),'Undefined saved-marginal r must be reported'
 r=(pi[mask].astype(np.float64)-q[mask].astype(np.float64))/denom;value=auc(target,1-r)
 np.savez_compressed(path,position_id=dataset.keys,y=dataset.y,c=dataset.c,step=q,prefix=pi,probability=p,r_conditional=direct_r,g1=g1,correction_mask=mask)
 result=dict(status='FROZEN_TRAIN_FORWARD_COMPLETE',domain=domain,configuration=label,AUROC=value,positions=int(mask.sum()),correction=int(target.sum()),continuation=int(len(target)-target.sum()),unknown_previous_labels=int(unknown),score='1-r, r=(saved Prefix-saved Step)/(1-saved Step); identical to TEST posthoc definition',direct_r_AUROC=auc(target,1-direct_r[mask].astype(np.float64)),isolated_g1_AUROC=auc(target,1-g1[mask].astype(np.float64)),selection=selected,checkpoint_SHA256=sha(checkpoint),prediction_SHA256=sha(path),source_worker_SHA256=sha(METHOD/'code/worker.py'),split_SHA256=sha(METHOD/'code/SPLIT.json'),train_positions=len(dataset.y),train_started=started,train_completed=time.time(),new_training=False,VAL_TEST_replayed=False)
 receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);del net,lp
