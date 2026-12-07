import os,sys,time,json,subprocess,fcntl
from pathlib import Path
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/reprobe_step_fixed_prefix_trajectory_seed43_20261207');C=R/'control';slot=int(sys.argv[1]);arm='ReProbeStepFixedPrefixTrajectory';targets=[('Factuality',52),('Factuality',55),('Factuality',56),('Logic',52),('Logic',53),('Logic',54),('Logic',61)];deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
def rd(p):return json.loads(p.read_text())
def write(p,v):q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v));q.replace(p)
def alive(pid):
 try:return not(Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].startswith('Z')
 except FileNotFoundError:return False
def memory():
 if Path('/sys/fs/cgroup/memory.max').exists():
  p=Path('/sys/fs/cgroup');limit=int((p/'memory.max').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.current').read_text());return limit,used-max(0,int(s.get('file',0))-int(s.get('shmem',0)))
 p=Path('/sys/fs/cgroup/memory');limit=int((p/'memory.limit_in_bytes').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.usage_in_bytes').read_text());return limit,used-max(0,int(s.get('total_cache',s.get('cache',0)))-int(s.get('total_shmem',s.get('shmem',0))))
def cpu():
 if Path('/sys/fs/cgroup/cpu.max').exists():
  p=Path('/sys/fs/cgroup');q,period=(p/'cpu.max').read_text().split();quota=float(q)/float(period) if q!='max' else os.cpu_count();stat=dict(x.split() for x in (p/'cpu.stat').read_text().splitlines());return quota,int(stat['usage_usec'])/1e6
 v=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us');q=int(v.read_text())/int(p.read_text()) if v.exists() and int(v.read_text())>0 else os.cpu_count();u=Path('/sys/fs/cgroup/cpuacct/cpuacct.usage');return q,int(u.read_text())/1e9 if u.exists() else 0

write(C/f'CACHE_ADOPTION_{slot}.json',dict(pid=os.getpid(),time=time.time(),worker_signals_sent=0))
while time.time()<deadline-50:
 active=[]
 for p in C.glob('CLAIM_*.json'):
  v=rd(p);t=v['task'];leaf=R/t['domain']/arm/f"layer_{t['layer']:02d}"
  if v['slot']==slot and not(leaf/'DONE.json').exists()and alive(v['pid']):active.append(v)
 total,used,util=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','));limit,working=memory();reserved=sum(v.get('gpu_reservation_bytes',8*2**30)for v in active);host=sum(v.get('host_reservation_bytes',8*2**30)for v in active)
 if sum(v.get('worker')=='worker_retry_fp32.py'for v in active)<2 and max(used*2**20,reserved)+7*2**30<total*2**20-3*2**30 and max(working,host)+8*2**30<limit-4*2**30:
  with(C/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for d,l in targets:
    leaf=R/d/arm/f'layer_{l:02d}';claim=C/f'CLAIM_{d}_{l}.json';v=rd(claim)
    if(leaf/'DONE.json').exists()or v.get('worker')=='worker_retry_fp32.py' or alive(v['pid']):continue
    log=R/'logs'/f'{d}_{l}.log';assert 'Nonfinite gradients; preserve prior valid checkpoint'in log.read_text()[-2500:]
    archive=leaf.parent/'failed_attempts'/f'layer_{l:02d}_BF16_nonfinite';assert not archive.exists();archive.parent.mkdir(exist_ok=True);leaf.rename(archive);leaf.mkdir();e=C/f'EXIT_{d}_{l}.json'
    if e.exists():e.rename(archive/'EXIT.json')
    meta=dict(prior_pid=v['pid'],reason='BF16 nonfinite gradient; original attempt retained',original_attempt=str(archive),precision='FP32 Step',same_seed_and_Adam_hyperparameters=True,time=time.time());write(leaf/'NUMERIC_RETRY.json',meta)
    proc=subprocess.Popen([sys.executable,'-u',str(S/'worker_retry_fp32.py'),'fit',d,str(l)],stdout=(R/'logs'/f'{d}_{l}_FP32.log').open('ab'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    v.update(slot=slot,pid=proc.pid,worker='worker_retry_fp32.py',gpu_reservation_bytes=7*2**30,host_reservation_bytes=8*2**30,numerical_retry=meta);write(claim,v);break
 write(C/f'LIVE_{slot}.json',dict(time=time.time(),active=[dict(task=v['task'],pid=v['pid'])for v in active],gpu=f'{total}, {used}, {util}',host_limit=limit,host_working=working,reserved=reserved,cpu_fraction=0,cpu_quota=cpu()[0],numeric_retry_controller=True))
 if all((R/d/arm/f'layer_{l:02d}/DONE.json').exists()for d,l in targets)and(R/'Logic'/arm/'layer_49/DONE.json').exists():
  subprocess.Popen([sys.executable,'-u',str(S/'controller_bounded_queue.py'),str(slot)],stdout=(R/'logs'/f'controller_bounded_queue_{slot}.log').open('ab'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);break
 time.sleep(3)
