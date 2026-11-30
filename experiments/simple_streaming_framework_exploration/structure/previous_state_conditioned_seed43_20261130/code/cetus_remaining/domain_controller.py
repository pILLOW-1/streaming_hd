#!/usr/bin/env python3
"""One continuous domain owner; profile first, disjoint bounded layer workers."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,time
W=Path(__file__).resolve().parent;C=json.loads((W/'CONFIG.json').read_text());R=Path(C['run']);domain=sys.argv[1];assert domain in C['domains'];base=R/'checkpoints'/domain/'SimpleStreaming';base.mkdir(parents=True,exist_ok=True);(R/'control').mkdir(exist_ok=True);budget={'Math':48,'Science':32,'Multi-hop':24}[domain]*2**30;workers={};start=time.time();failed=[]
def done(l):return(base/f'layer_{l:02d}/DONE.json').exists()
initial_completed=sum(done(l)for l in range(1,65))
def save(p,v):
 t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
with (base/'.domain_entry.lock').open('a')as owner:
 fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  for l,(p,claim,log)in list(workers.items()):
   if p.poll()is None:continue
   log.close();claim.close();del workers[l]
   if p.returncode or not done(l):failed.append(dict(layer=l,returncode=p.returncode))
  if failed:
   save(R/'reports'/('FAILED.'+domain+'.json'),dict(failed=failed,PBS_id=os.environ['PBS_JOBID']));raise SystemExit(1)
  pending=[l for l in range(1,65)if not done(l)]
  if not pending and not workers:break
  profiles=[json.loads(f.read_text())for f in base.glob('layer_*/RESOURCE_PROFILE.json')];gpu=max([p['gpu_peak_bytes']for p in profiles],default={'Math':22,'Science':10,'Multi-hop':4}[domain]*2**30);ram=max([p['host_peak_bytes']for p in profiles],default={'Math':32,'Science':16,'Multi-hop':8}[domain]*2**30)
  free,total=map(float,subprocess.check_output(['nvidia-smi','--id='+os.environ['SIMPLE_GPU_UUID'],'--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','));maximum=1 if not profiles else min(4,max(1,int(.84*budget/(ram+512*2**20))),max(1,int(.88*total*2**20/(gpu+450*2**20))))
  if len(workers)<maximum and free*2**20>gpu+512*2**20:
   for l in pending:
    if l in workers:continue
    leaf=base/f'layer_{l:02d}';leaf.mkdir(exist_ok=True);claim=(leaf/'.dispatch.lock').open('a')
    try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:claim.close();continue
    log=(R/'logs'/(domain+'.L'+str(l)+'.'+os.environ['PBS_JOBID']+'.log')).open('a');p=subprocess.Popen([sys.executable,'-u',str(W/'worker_cetus.py'),'fit',domain,str(l)],stdout=log,stderr=subprocess.STDOUT);workers[l]=(p,claim,log);break
  complete=sum(done(l)for l in range(1,65));save(R/'reports'/('LIVE.'+domain+'.json'),dict(PBS_id=os.environ['PBS_JOBID'],elapsed_seconds=time.time()-start,completed=complete,candidates=64,active_layers=list(workers),measured_GPU_peak_bytes=gpu,measured_host_peak_bytes=ram,profiled_parallelism=maximum,initial_completed=initial_completed,newly_completed=complete-initial_completed,estimated_remaining_seconds=(time.time()-start)/(complete-initial_completed)*(64-complete)if complete>initial_completed else None));time.sleep(2)
 subprocess.run([sys.executable,'-u',str(W/'worker_cetus.py'),'finalize',domain],check=True)
 subprocess.run([sys.executable,'-u',str(W/'accept_saved_cetus.py'),domain],check=True)
 save(R/'reports'/('TRAIN_AND_TEST_COMPLETE.'+domain+'.json'),dict(PBS_id=os.environ['PBS_JOBID'],elapsed_seconds=time.time()-start,layer_candidates=64,source='RAW_FIXED_EXP_ALL_STEPS_CURRENT_PARAMETER_RECURRENCE',CPU_acceptance_pending=False))
