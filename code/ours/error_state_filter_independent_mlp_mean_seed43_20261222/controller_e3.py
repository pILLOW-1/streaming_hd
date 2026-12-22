"""Finite, disjoint per-layer queue with resource-reserved independent fits."""
import os,sys,time,json,subprocess,hashlib,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/error_state_filter_independent_mlp_mean_seed43_20261222');ARMS=['IndependentMLPMean'];slot=int(sys.argv[1]);ctl=ROOT/'control'
def rd(p):return json.loads(p.read_text())
def write(p,v):
 t=p.with_name(p.name+'.'+str(os.getpid())+'.pending');t.write_text(json.dumps(v,indent=2));t.replace(p)
def mem():
 if Path('/sys/fs/cgroup/memory.max').exists():
  p=Path('/sys/fs/cgroup');limit=int((p/'memory.max').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.current').read_text());return limit,used-max(0,int(s.get('file',0))-int(s.get('shmem',0)))
 p=Path('/sys/fs/cgroup/memory');limit=int((p/'memory.limit_in_bytes').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.usage_in_bytes').read_text());return limit,used-max(0,int(s.get('total_cache',s.get('cache',0)))-int(s.get('total_shmem',s.get('shmem',0))))
def cpu():
 if Path('/sys/fs/cgroup/cpu.max').exists():
  p=Path('/sys/fs/cgroup');q,period=(p/'cpu.max').read_text().split();quota=float(q)/float(period) if q!='max' else os.cpu_count();stat=dict(x.split() for x in (p/'cpu.stat').read_text().splitlines());return quota,int(stat['usage_usec'])/1e6
 v=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us');q=int(v.read_text())/int(p.read_text()) if v.exists() and int(v.read_text())>0 else os.cpu_count();u=Path('/sys/fs/cgroup/cpuacct/cpuacct.usage');return q,int(u.read_text())/1e9 if u.exists() else 0
# Observed maximum over live fits after TRAIN and VAL, updated over time.
# Initial reservations are the preceding event filter's measured GPU/RSS peaks
# including its headroom. New epoch measurements replace them after two layers.
need={'Logic':3*2**30,'Factuality':3*2**30,'Science':6*2**30}
hostneed={'Logic':5413249351,'Factuality':3421831659,'Science':4299579473}
next_calibration=0

def calibrate():
 global next_calibration
 now=time.time()
 if now<next_calibration:return
 next_calibration=now+30
 for domain in need:
  rows=[rd(p) for p in (ROOT/domain/ARMS[0]).glob('layer_*/PROGRESS.json') if (p.parent/'DONE.json').exists()]
  if len(rows)<2:continue
  # nvidia-smi measured 380-515 MiB overhead above PyTorch peak, separate from allocator.
  need[domain]=int(max(r['gpu_peak'] for r in rows)*1.21+640*2**20)
  # ru_maxrss includes clean, reclaimable token-bank mappings; reserve actual anonymous RSS.
  floor={'Logic':4,'Factuality':3,'Science':6}[domain]*2**30
  anon=[]
  for v in active.values():
   if v['task']['domain']!=domain:continue
   try:
    lines=(Path('/proc')/str(v['p'].pid)/'status').read_text().splitlines()
    anon.append(int(next(line for line in lines if line.startswith('RssAnon:')).split()[1])*1024)
   except (FileNotFoundError,ProcessLookupError,StopIteration):pass
  hostneed[domain]=max(floor,hostneed[domain],int(min(max(anon,default=0),5*2**30)*1.3)+512*2**20)

tasks=[dict(domain=d,layer=l) for l in sorted(range(1,65),key=lambda l:abs(l-47)) for d in ['Science','Logic','Factuality']];active={};last_admit=0;previous_time=time.time();quota,lastcpu=cpu();history=[]
if slot in (1,2): tasks.sort(key=lambda t:t["domain"]=="Science")
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  if (ROOT/self.task['domain']/ARMS[0]/f"layer_{self.task['layer']:02d}/DONE.json").exists():return 0
  p=Path('/proc')/str(self.pid)
  if not p.exists() or p.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):
   return 0 if (ROOT/self.task['domain']/ARMS[0]/f"layer_{self.task['layer']:02d}/DONE.json").exists() else 255
  cmd=p.joinpath('cmdline').read_bytes().split(b'\0')
  if not any(cmd):return None
  assert any(str(HERE/n).encode()in cmd for n in ['worker.py','worker_v3.py','worker_v4.py','fast_inputs.py','cache_fit.py'])and self.task['domain'].encode() in cmd and str(self.task['layer']).encode() in cmd
  return None
 def wait(self,timeout):
  end=time.time()+timeout
  while self.poll() is None and time.time()<end:time.sleep(1)
  if self.poll() is None:raise subprocess.TimeoutExpired('adopted owned fit',timeout)
for path in ctl.glob('CLAIM_*.json'):
 row=rd(path);task=row['task'];key=task['domain']+'_'+str(task['layer'])
 if row['slot']!=slot or (ROOT/task['domain']/ARMS[0]/f"layer_{task['layer']:02d}/DONE.json").exists() or (ctl/('EXIT_'+key+'.json')).exists():continue
 proc=Adopted(row['pid'],task)
 if proc.poll()is not None:continue
 active[key]=dict(p=proc,task=task,log=None)
write(ctl/f'CACHE_ADOPTION_{slot}.json',dict(time=time.time(),pid=os.getpid(),adopted=[dict(pid=v['p'].pid,task=v['task']) for v in active.values()],worker_signals_sent=0))

def drained():
 """Under the queue lock, every unfinished fit must be owned elsewhere."""
 if not (ctl/f'DRAIN_REQUEST_{slot}.json').is_file():
  return False
 for task in tasks:
  d,l=task['domain'],task['layer'];key=f'{d}_{l}'
  if (ROOT/d/ARMS[0]/f'layer_{l:02d}'/'DONE.json').is_file():continue
  claim=ctl/f'CLAIM_{key}.json'
  if not claim.is_file() or rd(claim)['slot']==slot or (ctl/f'EXIT_{key}.json').exists():
   return False
 for d in ['Logic','Factuality','Science']:
  mark=ctl/f'FINAL_{d}_{ARMS[0]}.json'
  if mark.is_file() and rd(mark)['slot']==slot and not (ROOT/d/ARMS[0]/'INDEPENDENT_ACCEPTANCE.json').is_file():
   return False
 write(ctl/f'IDLE_RELEASE_{slot}.json',dict(slot=slot,arm=ARMS[0],pid=os.getpid(),time=time.time(),unfinished_owned_elsewhere=True))
 return True

def requeue_io_failure(key,v,rc):
 if rc==0 or time.time()>rd(ROOT/'BUDGET.json')['deadline']-180:return
 log=ROOT/'logs'/(key+'.log')
 if not log.is_file():return
 with log.open('rb') as stream:
  stream.seek(max(0,log.stat().st_size-4096));last=stream.read().rstrip().splitlines()[-1:]
 if not last:return
 transient=next((reason for reason in (b'OSError: [Errno 5] Input/output error',b'OSError: [Errno 116] Stale file handle',b'TimeoutError: [Errno 110] Connection timed out',b'ConnectionResetError: [Errno 104] Connection reset') if reason in last[0]),None)
 if not transient:return
 with (ctl/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);claim=ctl/f'CLAIM_{key}.json';retry=ctl/f'RETRY_ONCE_{key}.json'
  if not claim.exists() or retry.exists():return
  owner=rd(claim)
  if owner['slot']!=slot or owner['pid']!=v['p'].pid:return
  lf=ROOT/v['task']['domain']/ARMS[0]/f"layer_{v['task']['layer']:02d}"
  if (lf/'DONE.json').exists():return
  write(retry,dict(owner=owner,error=transient.decode(),time=time.time(),resume_checkpoint=(lf/'resume.pt').is_file()))
  (ctl/f'EXIT_{key}.json').replace(ctl/f'FIRST_EXIT_{key}.json')
  claim.replace(ctl/f'FIRST_CLAIM_{key}.json')

while time.time()<rd(ROOT/'BUDGET.json')['deadline']-195:
 for key,v in list(active.items()):
  rc=v['p'].poll()
  if rc is not None:
   write(ctl/('EXIT_'+key+'.json'),dict(task=v['task'],slot=slot,returncode=rc,time=time.time(),done=(ROOT/v['task']['domain']/ARMS[0]/f"layer_{v['task']['layer']:02d}/DONE.json").exists()))
   if v['log'] is not None:v['log'].close()
   requeue_io_failure(key,v,rc);del active[key]
 calibrate();now=time.time();quota,usedcpu=cpu();cpu_fraction=(usedcpu-lastcpu)/max(.001,now-previous_time)/quota;lastcpu=usedcpu;previous_time=now
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();total,used,util=map(float,gpu.split(','));limit,working=mem();reserved=sum(need[v['task']['domain']] for v in active.values());all_done=sum((ROOT/t['domain']/ARMS[0]/f"layer_{t['layer']:02d}/DONE.json").exists() for t in tasks)
 if all((ROOT/d/a/'INDEPENDENT_ACCEPTANCE.json').exists()for d in ['Logic','Factuality','Science']for a in ARMS):break
 admitted=None
 ready=not active and any(not (ctl/f'FINAL_{d}_{ARMS[0]}.json').exists() and len(list((ROOT/d/ARMS[0]).glob('layer_*/DONE.json')))==64 for d in ['Logic','Factuality','Science'])
 if not ready and not (ROOT/'STOP').exists() and now-last_admit>=3 and len(active)<min(16,max(3,int(quota*1.2))) and (not active or cpu_fraction<.80):
  with (ctl/'queue.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for task in tasks:
    key=task['domain']+'_'+str(task['layer']);claim=ctl/('CLAIM_'+key+'.json');out=ROOT/task['domain']/ARMS[0]/f"layer_{task['layer']:02d}"
    if (out/'DONE.json').exists() or claim.exists():continue
    size=need[task['domain']]
    # Peak measurements on larger GPUs include a variable-size optional token cache.
    # Reserve 14 GiB on an otherwise empty card. Cache allocation uses only surplus.
    if task['domain']=='Science' and not active:size=int(13.8*2**30)
    if task['domain']=='Science' and active and not any(v['task']['domain']=='Science' for v in active.values()):continue
    if task['domain']!='Science' and any(v['task']['domain']=='Science' for v in active.values()):continue
    # On a 31GB host two Science banks thrash its page cache. Admit one there.
    if task['domain']=='Science' and limit<36*2**30 and any(v['task']['domain']=='Science' for v in active.values()):continue
    disk_budget={'Logic':6,'Science':29,'Factuality':3}
    if sum(disk_budget[v['task']['domain']] for v in active.values())+disk_budget[task['domain']]>78:continue
    predecessor=0
    if task['domain']=='Science' and any(v['task']['domain']=='Science' for v in active.values()):
     if len(active)!=1:continue
     prev=next(iter(active.values()))
     other=ROOT/'Science'/ARMS[0]/f"layer_{prev['task']['layer']:02d}"
     free=os.statvfs('/tmp')
     if prev['task']['domain']=='Science' and (other/'INPUT_PINS.json').exists() and free.f_bavail*free.f_frsize>30*2**30:
      predecessor=prev['p'].pid
     else:continue
    if (not predecessor and max(used*2**20,reserved)+size>total*2**20-max(2*2**30,total*2**20*.10)) or max(working,sum(hostneed[v['task']['domain']]for v in active.values()))+hostneed[task['domain']]>limit-max(4*2**30,limit*.10):continue
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(HERE/'cache_fit.py'),'fit',task['domain'],str(task['layer']),str(predecessor)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    write(claim,dict(slot=slot,pid=p.pid,task=task,time=now,wait_for_gpu_owner=predecessor));active[key]=dict(p=p,task=task,log=log);last_admit=now;admitted=task;history.append(dict(time=now,task=task,workers=len(active),cpu_fraction=cpu_fraction,gpu=gpu,host_working=working));break
 if not active:
  final_process=None
  with(ctl/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for domain in ['Logic','Factuality','Science']:
    for arm in ARMS:
     f=ctl/f'FINAL_{domain}_{arm}.json';base=ROOT/domain/arm
     if f.exists()or not all((base/f'layer_{l:02d}/DONE.json').exists()for l in range(1,65)):continue
     size='trajectory';cmd=f'{sys.executable} {HERE/"worker_v4.py"} finalize {domain} && {sys.executable} {HERE/"accept.py"} {domain}';log=(ROOT/'logs'/f'final_{domain}_{size}.log').open('ab');final_process=subprocess.Popen(['bash','-lc',cmd],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);write(f,dict(slot=slot,pid=final_process.pid,time=time.time()));break
    if final_process:break
   if not final_process and drained():break
  if final_process:final_process.wait();log.close()
 write(ctl/f'LIVE_{slot}.json',dict(time=now,active=[dict(task=v['task'],pid=v['p'].pid) for v in active.values()],done=all_done,cpu_quota=quota,cpu_fraction=cpu_fraction,gpu=gpu,host_limit=limit,host_working=working,reserved=reserved,host_reserved=sum(hostneed[v['task']['domain']] for v in active.values()),per_fit_gpu=need,per_fit_host=hostneed,admissions=history[-20:]));time.sleep(3)
# Workers observe the shared deadline and save full mid-epoch state. Do not start new work.
for v in active.values():
 try:v['p'].wait(timeout=40)
 except subprocess.TimeoutExpired:pass
write(ctl/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time(),done=sum((ROOT/t['domain']/ARMS[0]/f"layer_{t['layer']:02d}/DONE.json").exists() for t in tasks)))
