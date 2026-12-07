"""Disjoint independent layer fits; measured GPU/CPU/RAM and local-copy admission."""
import os,sys,time,json,subprocess,fcntl,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/reprobe_step_fixed_prefix_trajectory_seed43_20261207');ARM='ReProbeStepFixedPrefixTrajectory';slot=int(sys.argv[1]);ctl=ROOT/'control'
def rd(p):return json.loads(p.read_text())
def write(p,v):q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v));q.replace(p)
deadline=rd(ROOT/'BUDGET.json')['deadline']
while not(ROOT/'reports/SOURCE_PROFILE.json').exists()and time.time()<deadline-60:time.sleep(1)
profile=rd(ROOT/'reports/SOURCE_PROFILE.json');tasks=[dict(domain=d,layer=l)for l in range(1,65)for d in ['Factuality','Logic','Science']];active={};history=[];last_admit=0
def memory():
 if Path('/sys/fs/cgroup/memory.max').exists():
  p=Path('/sys/fs/cgroup');limit=int((p/'memory.max').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.current').read_text());return limit,used-max(0,int(s.get('file',0))-int(s.get('shmem',0)))
 p=Path('/sys/fs/cgroup/memory');limit=int((p/'memory.limit_in_bytes').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.usage_in_bytes').read_text());return limit,used-max(0,int(s.get('total_cache',s.get('cache',0)))-int(s.get('total_shmem',s.get('shmem',0))))
def cpu():
 if Path('/sys/fs/cgroup/cpu.max').exists():
  p=Path('/sys/fs/cgroup');q,period=(p/'cpu.max').read_text().split();quota=float(q)/float(period) if q!='max' else os.cpu_count();stat=dict(x.split() for x in (p/'cpu.stat').read_text().splitlines());return quota,int(stat['usage_usec'])/1e6
 v=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us');q=int(v.read_text())/int(p.read_text()) if v.exists() and int(v.read_text())>0 else os.cpu_count();u=Path('/sys/fs/cgroup/cpuacct/cpuacct.usage');return q,int(u.read_text())/1e9 if u.exists() else 0
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  if(ROOT/self.task['domain']/ARM/f"layer_{self.task['layer']:02d}/DONE.json").exists():return 0
  p=Path('/proc')/str(self.pid)
  try:
   if p.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):return 255
  except FileNotFoundError:return 255
  return None
 def wait(self,timeout):
  end=time.time()+timeout
  while self.poll()is None and time.time()<end:time.sleep(1)
  if self.poll()is None:raise subprocess.TimeoutExpired('owned fit',timeout)
for claim in ctl.glob('CLAIM_*.json'):
 row=rd(claim);task=row['task'];key=task['domain']+'_'+str(task['layer'])
 if row['slot']!=slot or (ROOT/task['domain']/ARM/f"layer_{task['layer']:02d}/DONE.json").exists()or(ctl/('EXIT_'+key+'.json')).exists():continue
 proc=Adopted(row['pid'],task)
 if proc.poll()is None:active[key]=dict(process=proc,task=task,log=None)
last_clock=time.time();quota,last_cpu=cpu();write(ctl/f'CACHE_ADOPTION_{slot}.json',dict(time=time.time(),pid=os.getpid(),adopted=[dict(pid=v['process'].pid,task=v['task'])for v in active.values()],worker_signals_sent=0))
while time.time()<deadline-50:
 for key,v in list(active.items()):
  rc=v['process'].poll()
  if rc is not None:
   write(ctl/('EXIT_'+key+'.json'),dict(task=v['task'],slot=slot,returncode=rc,done=(ROOT/v['task']['domain']/ARM/f"layer_{v['task']['layer']:02d}/DONE.json").exists(),time=time.time()));v['log'].close()if v['log']is not None else None;del active[key]
 now=time.time();quota,used_cpu=cpu();fraction=(used_cpu-last_cpu)/max(.001,now-last_clock)/quota;last_cpu=used_cpu;last_clock=now
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();total,used,util=map(float,gpu.split(','));limit,working=memory();disk=shutil.disk_usage('/tmp').free
 needs={}
 for domain in profile:
  peaks=[rd(p)['gpu_peak']for p in(ROOT/domain/ARM).glob('layer_*/FIRST_UPDATE.json')]
  needs[domain]=int(max(peaks)*1.15+256*2**20)if peaks else min(profile[domain]['copy_bytes'],8*2**30)+profile[domain]['prefix_bytes']+5*2**30
 old_needs=needs.copy();needs['Logic']-=max(0,min(profile['Logic']['copy_bytes'],8*2**30)-2*2**30)
 if slot==1:needs['Science']-=3*2**30
 def reserves(v):
  claim=rd(ctl/('CLAIM_'+v['task']['domain']+'_'+str(v['task']['layer'])+'.json'));d=v['task']['domain'];return claim.get('gpu_reservation_bytes',old_needs[d]),claim.get('host_reservation_bytes',max(2*2**30,profile[d]['copy_bytes']-8*2**30+2*2**30))
 reserved=sum(reserves(v)[0]for v in active.values());pending_copy=sum(profile[v['task']['domain']]['copy_bytes']for v in active.values()if not(ROOT/v['task']['domain']/ARM/f"layer_{v['task']['layer']:02d}/INPUT_READY.json").exists())
 # Warm-up each card first; admit measured independent fits as resources allow.
 warmed=not active or any(ROOT.glob('*/*/layer_*/FIRST_UPDATE.json'))
 if warmed and now-last_admit>=3 and len(active)<8 and (not active or fraction<.80):
  with(ctl/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for task in tasks:
    if slot==1 and task['domain']!='Science' and any(not(ROOT/'Science'/ARM/f'layer_{l:02d}/DONE.json').exists()for l in range(1,65)):continue
    key=task['domain']+'_'+str(task['layer']);claim=ctl/('CLAIM_'+key+'.json');out=ROOT/task['domain']/ARM/f"layer_{task['layer']:02d}"
    if claim.exists()or(out/'DONE.json').exists():continue
    need=needs[task['domain']];cap=(2 if task['domain']=='Logic'else 5 if slot==1 and task['domain']=='Science'else 8)*2**30;host=max(2*2**30,profile[task['domain']]['copy_bytes']-cap+(3 if task['domain']=='Science'else 2)*2**30);copy=0
    if max(used*2**20,reserved)+need>total*2**20-3*2**30 or max(working,sum(reserves(v)[1]for v in active.values()))+host>limit-4*2**30:continue
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker_bounded_queue.py'),'fit',task['domain'],str(task['layer'])],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','REPROBE_SCIENCE_GPU_GIB':str(5 if slot==1 else 8)})
    write(claim,dict(slot=slot,pid=p.pid,task=task,time=now,gpu_reservation_bytes=need,host_reservation_bytes=host,worker='worker_bounded_queue.py'));active[key]=dict(process=p,task=task,log=log);last_admit=now;history.append(dict(time=now,task=task,workers=len(active),gpu=gpu,host_working=working,disk_free=disk,projected_gpu=need));break
 write(ctl/f'LIVE_{slot}.json',dict(time=now,active=[dict(task=v['task'],pid=v['process'].pid)for v in active.values()],done=sum((ROOT/t['domain']/ARM/f"layer_{t['layer']:02d}/DONE.json").exists()for t in tasks),gpu=gpu,cpu_quota=quota,cpu_fraction=fraction,host_limit=limit,host_working=working,reserved=reserved,disk_free=disk,admissions=history[-20:]))
 if all((ROOT/d/ARM/'INDEPENDENT_ACCEPTANCE.json').exists()for d in profile):break
 time.sleep(3)
for v in active.values():
 try:v['process'].wait(timeout=max(1,deadline-time.time()-12))
 except subprocess.TimeoutExpired:pass
write(ctl/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time()))
