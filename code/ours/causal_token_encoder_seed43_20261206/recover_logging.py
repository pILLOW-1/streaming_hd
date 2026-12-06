import sys,json
sys.path.insert(0,'workspaces/streaming_hd/ours/causal_token_encoder_seed43_20261206');import control as c
active=[]
for slot in range(4):
 code=f'''from pathlib import Path
import json
found=[]
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:a=[x for x in (p/'cmdline').read_bytes().decode().split(chr(0)) if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if len(a)>=4 and a[-4] in [{(c.REMOTE+'/worker.py')!r},{(c.REMOTE+'/worker_io4.py')!r}] and a[-3]=='fit':found.append(dict(slot={slot},pid=int(p.name),domain=a[-2],layer=int(a[-1])))
print(json.dumps(found))'''
 active.extend(json.loads(c.command(slot,code)))
c.write(c.STATE/'ORPHAN_ACTIVE_PROCESS_SNAPSHOT.json',dict(active=active))
code=f'''import json,fcntl,hashlib,copy,os,torch
from pathlib import Path
r=Path({c.RUN!r});s=Path({c.REMOTE!r});active={active!r};active_keys={{(x['domain'],x['layer']) for x in active}};recovered=[];skipped=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
oldsha=sha(s/'worker.py');newsha=sha(s/'worker_io4.py');assert json.loads((r/'reports/IO4_EQUIVALENCE_GATE.json').read_text())['status']=='PASS'
def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
with (r/'control/queue.lock').open('a') as queue:
 fcntl.flock(queue,fcntl.LOCK_EX)
 for d in ['Logic','Factuality','Science']:
  for layer in range(1,65):
   tag=r/'control'/('claim_%s_%02d.json'%(d,layer));leaf=r/d/'CausalTokenEncoder64L1'/('layer_%02d'%layer)
   if not tag.exists() or (leaf/'DONE.json').exists() or (d,layer) in active_keys:continue
   lock=(leaf/'.lock').open('a')
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:skipped.append(dict(domain=d,layer=layer,reason='actual_owner_lock_busy'));lock.close();continue
   proof=dict(domain=d,layer=layer,prior_claim=json.loads(tag.read_text()),model_optimizer_RNG_unchanged=True,model_replay=False)
   for name in ['resume.pt','mid_epoch.pt']:
    path=leaf/name
    if not path.exists():continue
    state=torch.load(path,map_location='cpu',weights_only=False);before=copy.deepcopy(state);oldworker=state['pins']['worker'];assert oldworker in [oldsha,newsha]
    proof[name]=dict(epoch=state['epoch'],old_sha256=sha(path),old_worker_sha256=oldworker,new_worker_sha256=newsha)
    if oldworker==oldsha:
     backup=leaf/(name+'.before_io4.preserved');assert not backup.exists();os.link(path,backup)
     state['pins']['worker']=newsha;pending=leaf/(name+'.io4.pending');torch.save(state,pending);readback=torch.load(pending,map_location='cpu',weights_only=False)
     readback['pins']['worker']=oldsha;assert equal(before,readback),'Any state difference beyond equivalent reader pin is forbidden'
     pending.replace(path);proof[name]['new_sha256']=sha(path)
   pins=leaf/'INPUT_PINS.json'
   if pins.exists() and not (leaf/'INPUT_PINS.before_recovery.json').exists():(leaf/'INPUT_PINS.before_recovery.json').write_bytes(pins.read_bytes())
   (leaf/'IO_EQUIVALENT_FULL_STATE_RECOVERY.json').write_text(json.dumps(proof,indent=2))
   tag.rename(tag.with_suffix('.pipe_orphan_retired.json'));recovered.append(dict(domain=d,layer=layer,has_full_state=(leaf/'resume.pt').exists() or (leaf/'mid_epoch.pt').exists()))
   fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
result=dict(recovered=recovered,skipped=skipped,actual_processes=active,completed_layers_untouched=True,exact_model_optimizer_RNG_readback=True)
(r/'reports/LOG_PIPE_FULL_STATE_RECOVERY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''
wrapped="import subprocess;subprocess.run(['/opt/causal_venv/bin/python','-c',"+repr(code)+"],check=True)"
result=c.command(0,wrapped);print(result);c.write(c.STATE/'LOG_PIPE_FULL_STATE_RECOVERY.json',json.loads(result))
