"""Finite, disjoint per-layer queue with resource-reserved independent fits."""
import os,sys,time,json,subprocess,hashlib,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/previous_state_trajectory_batch_seed43_20261207');ARMS=['PreviousStateTrajectoryBatch'];slot=int(sys.argv[1]);ctl=ROOT/'control'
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
plan=rd(HERE/'SPLIT.json');need={}
for d in ['Logic','Factuality','Science']:
 n=sum(len(r.get('all_spans',range(max(r['retained_original_step_ids'])+1))) for r in plan['domains'][d]['records'] if r['split'] in ['train','val']);need[d]=n*5120*8+int(0.9*2**30)
measured={'Logic': {'measured_layers': 29, 'host_peak': 4760326144, 'gpu_peak': 2199912448, 'max_epoch_seconds': 0.5504374504089355}, 'Factuality': {'measured_layers': 34, 'host_peak': 2569027584, 'gpu_peak': 1000341504, 'max_epoch_seconds': 0.28989577293395996}, 'Science': {'measured_layers': 15, 'host_peak': 9055387648, 'gpu_peak': 9059696640, 'max_epoch_seconds': 1.1239807605743408}}
hostneed={d:int(measured[d]['host_peak']*1.20)for d in need}
need={d:max(v,int(measured[d]['gpu_peak']*1.08))for d,v in need.items()}

tasks=[dict(domain=d,layer=l) for l in range(1,65) for d in ['Science','Logic','Factuality']];active={};last_admit=0;previous_time=time.time();quota,lastcpu=cpu();history=[]
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  if (ROOT/self.task['domain']/ARMS[0]/f"layer_{self.task['layer']:02d}/DONE.json").exists():return 0
  p=Path('/proc')/str(self.pid)
  if not p.exists() or p.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):
   return 0 if (ROOT/self.task['domain']/ARMS[0]/f"layer_{self.task['layer']:02d}/DONE.json").exists() else 255
  cmd=p.joinpath('cmdline').read_bytes().split(b'\0')
  if not any(cmd):return None
  assert any(str(HERE/n).encode()in cmd for n in ['worker.py','worker_fast.py'])and self.task['domain'].encode() in cmd and str(self.task['layer']).encode() in cmd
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

while time.time()<rd(ROOT/'BUDGET.json')['deadline']-50:
 for key,v in list(active.items()):
  rc=v['p'].poll()
  if rc is not None:
   write(ctl/('EXIT_'+key+'.json'),dict(task=v['task'],slot=slot,returncode=rc,time=time.time(),done=(ROOT/v['task']['domain']/ARMS[0]/f"layer_{v['task']['layer']:02d}/DONE.json").exists()));v['log'].close() if v['log'] is not None else None;del active[key]
 now=time.time();quota,usedcpu=cpu();cpu_fraction=(usedcpu-lastcpu)/max(.001,now-previous_time)/quota;lastcpu=usedcpu;previous_time=now
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();total,used,util=map(float,gpu.split(','));limit,working=mem();reserved=sum(need[v['task']['domain']] for v in active.values());all_done=sum((ROOT/t['domain']/ARMS[0]/f"layer_{t['layer']:02d}/DONE.json").exists() for t in tasks)
 if all((ROOT/d/a/'INDEPENDENT_ACCEPTANCE.json').exists()for d in ['Logic','Factuality','Science']for a in ARMS):break
 admitted=None
 if now-last_admit>=3 and len(active)<8 and (not active or cpu_fraction<.80):
  with (ctl/'queue.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for task in tasks:
    key=task['domain']+'_'+str(task['layer']);claim=ctl/('CLAIM_'+key+'.json');out=ROOT/task['domain']/ARMS[0]/f"layer_{task['layer']:02d}"
    if (out/'DONE.json').exists() or claim.exists():continue
    size=need[task['domain']]
    if max(used*2**20,reserved)+size>total*2**20-3*2**30 or max(working,sum(hostneed[v['task']['domain']]for v in active.values()))+hostneed[task['domain']]>limit-8*2**30:continue
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker_fast.py'),'fit',task['domain'],str(task['layer'])],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    write(claim,dict(slot=slot,pid=p.pid,task=task,time=now));active[key]=dict(p=p,task=task,log=log);last_admit=now;admitted=task;history.append(dict(time=now,task=task,workers=len(active),cpu_fraction=cpu_fraction,gpu=gpu,host_working=working));break
 if not active:
  final_process=None
  with(ctl/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for domain in ['Logic','Factuality','Science']:
    for arm in ARMS:
     f=ctl/f'FINAL_{domain}_{arm}.json';base=ROOT/domain/arm
     if f.exists()or not all((base/f'layer_{l:02d}/DONE.json').exists()for l in range(1,65)):continue
     size='trajectory';cmd=f'{sys.executable} {HERE/"worker.py"} finalize {domain} && {sys.executable} {HERE/"accept.py"} {domain}';log=(ROOT/'logs'/f'final_{domain}_{size}.log').open('ab');final_process=subprocess.Popen(['bash','-lc',cmd],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);write(f,dict(slot=slot,pid=final_process.pid,time=time.time()));break
    if final_process:break
  if final_process:final_process.wait();log.close()
 write(ctl/f'LIVE_{slot}.json',dict(time=now,active=[dict(task=v['task'],pid=v['p'].pid) for v in active.values()],done=all_done,cpu_quota=quota,cpu_fraction=cpu_fraction,gpu=gpu,host_limit=limit,host_working=working,reserved=reserved,admissions=history[-20:]));time.sleep(3)
# Workers observe the shared deadline and save full mid-epoch state. Do not start new work.
for v in active.values():
 try:v['p'].wait(timeout=40)
 except subprocess.TimeoutExpired:pass
write(ctl/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time(),done=sum((ROOT/t['domain']/ARMS[0]/f"layer_{t['layer']:02d}/DONE.json").exists() for t in tasks)))
