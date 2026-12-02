"""One-time full-state continuation; no detector replay or configuration change."""
from pathlib import Path
import os,signal,time,json,hashlib,shutil,subprocess
import torch,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
ROOT=Path(__file__).resolve().parent.parent;code=ROOT/'code';leaf=ROOT/'Logic/HaMIStepPreviousState/layer_02';ctl=ROOT/'control';report=ROOT/'reports/TAIL_CONTINUATION_STATUS.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(v):report.write_text(json.dumps(v,indent=2))
def alive(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.exists()and p.read_text().split()[2]!='Z'
def wait_dead(pid):
 deadline=time.monotonic()+12
 while alive(pid):
  assert time.monotonic()<deadline;time.sleep(.05)
if(leaf/'DONE.json').exists():save(dict(status='ORIGINAL_FIT_ALREADY_DONE_NO_CONTINUATION'));raise SystemExit(0)
assert not(leaf/'VECTORIZED_CONTINUATION.json').exists(),'Inspect prior attempt before retry'
gate=json.loads((ROOT/'reports/VECTORIZATION_GATE.json').read_text());assert gate['status'].startswith('PASS_')
assert sha(code/'reader_v2.py')==gate['new_reader_SHA256']
old_pid=264;controller=json.loads((ctl/'LAUNCH_0.json').read_text());old_ctl=controller['PID'];paused=False;killed=False;ctl_killed=False;success=False
assert str(code/'worker.py').encode()in(Path('/proc')/str(old_pid)/'cmdline').read_bytes().split(bytes([0]))
assert str(code/'controller_v4.py').encode()in(Path('/proc')/str(old_ctl)/'cmdline').read_bytes().split(bytes([0]))
(ctl/'GLOBAL_RECOVERY_HOLD').touch(exist_ok=True)
try:
 os.kill(old_ctl,signal.SIGSTOP);os.kill(old_pid,signal.SIGSTOP);paused=True
 state=torch.load(leaf/'resume.pt',map_location='cpu',weights_only=False);best=torch.load(leaf/'best.pt',map_location='cpu',weights_only=True)
 assert state['epoch']>=18 and state['pins'][2]['worker_SHA256']==sha(code/'worker.py')and state['pins'][2]['reader_SHA256']==sha(code/'reader.py')
 assert all(k in state for k in ['model','optimizer','order_rng','torch_rng','cuda_rng','best'])
 if state['best']['epoch']==state['epoch']:assert all(torch.equal(best[k],v)for k,v in state['model'].items())
 with np.load(leaf/'val.npz',allow_pickle=False)as z:
  p=z['probability'];auc=.5*(roc_auc_score(z['y'],p[:,0])+roc_auc_score(z['c'],p[:,:2].sum(1)));ap=.5*(average_precision_score(z['y'],p[:,0])+average_precision_score(z['c'],p[:,:2].sum(1)));bce=.5*(log_loss(z['y'],p[:,0])+log_loss(z['c'],p[:,:2].sum(1)))
  for name,value in [('mean_AUROC',auc),('mean_AP',ap),('mean_BCE',bce)]:assert abs(value-state['best']['metrics'][name])<1e-12,('Retry at a consistent checkpoint boundary',name)
  plan=json.loads((code/'SPLIT.json').read_text());rows=[r for r in plan['domains']['Logic']['records']if r['split']=='val'];keys=np.asarray([f"{r['sample_id']}:{i}"for r in rows for i in r['retained_original_step_ids']]);assert np.array_equal(keys,z['position_id'])
 backups={}
 for name,dest in [('resume.pt','resume.before_vectorization.pt'),('best.pt','best.before_vectorization.pt'),('val.npz','val.before_vectorization.npz')]:
  assert not(leaf/dest).exists();shutil.copyfile(leaf/name,leaf/dest);assert sha(leaf/name)==sha(leaf/dest);backups[dest]=sha(leaf/dest)
 v=dict(status='FULL_STATE_AND_SAVED_VAL_VERIFIED_BEFORE_CONTINUATION',domain='Logic',layer=2,epoch=state['epoch'],best_epoch=state['best']['epoch'],original_resume_SHA256=sha(leaf/'resume.pt'),backups=backups,old_worker_SHA256=sha(code/'worker.py'),old_reader_SHA256=sha(code/'reader.py'),new_worker_SHA256=sha(code/'worker_cont.py'),new_reader_SHA256=sha(code/'reader_v2.py'),all_optimizer_BN_RNG_preserved=True,extra_model_inference=False,scientific_contract_unchanged=True,old_PID=old_pid,old_controller_PID=old_ctl)
 (leaf/'VECTORIZED_CONTINUATION.json').write_text(json.dumps(v,indent=2));save(v)
 os.kill(old_pid,signal.SIGKILL);killed=True;wait_dead(old_pid)
 os.kill(old_ctl,signal.SIGKILL);ctl_killed=True;wait_dead(old_ctl)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 p=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(code/'worker_cont.py'),'fit','Logic','2'],env=env,stdin=subprocess.DEVNULL,stdout=(ROOT/'logs/Logic.L02.full_state_continuation.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
 (leaf/'WORKER_ENTRY.json').write_text(json.dumps(dict(entry='worker_cont.py',continuation='VECTORIZED_CONTINUATION.json')))
 (ctl/'RECOVER_0.json').write_text(json.dumps([dict(domain='Logic',layer=2,pid=p.pid,entry='worker_cont.py')]))
 (ctl/'RECOVERY_READY_0.json').unlink(missing_ok=True);(ctl/'LAUNCH_BEFORE_TAIL_0.json').write_text(json.dumps(controller))
 c=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(code/'controller_v5.py'),'0'],env=env,stdin=subprocess.DEVNULL,stdout=(ROOT/'logs/controller_v5.0.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
 (ctl/'LAUNCH_0.json').write_text(json.dumps(dict(slot=0,PID=c.pid,entry='controller_v5.py',previous_controller_PID=old_ctl)))
 deadline=time.monotonic()+15
 while not(ctl/'RECOVERY_READY_0.json').exists():
  assert time.monotonic()<deadline and alive(c.pid);time.sleep(.1)
 ready=json.loads((ctl/'RECOVERY_READY_0.json').read_text());assert any(x['pid']==p.pid and x['layer']==2 for x in ready['active']);(ctl/'GLOBAL_RECOVERY_HOLD').unlink();success=True
 v.update(status='FULL_STATE_CONTINUATION_RUNNING',migration_record='Logic/HaMIStepPreviousState/layer_02/VECTORIZED_CONTINUATION.json',new_fit_PID=p.pid,new_controller_PID=c.pid,ready=ready);save(v)
finally:
 if not killed and paused and alive(old_pid):os.kill(old_pid,signal.SIGCONT)
 if not ctl_killed and paused and alive(old_ctl):os.kill(old_ctl,signal.SIGCONT)
 if not killed and not ctl_killed:(ctl/'GLOBAL_RECOVERY_HOLD').unlink(missing_ok=True)
