"""Finite independent fixed-layer queue; measured memory admission and refill."""
import os,sys,json,time,subprocess,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_probe_iteration_curves_seed43_20261206');ctl=ROOT/'control'
def rd(p):return json.loads(p.read_text())
def save(p,v):
 q=p.with_name(p.name+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def memory():
 p=Path('/sys/fs/cgroup')
 if (p/'memory.max').exists():
  s=dict(x.split()for x in (p/'memory.stat').read_text().splitlines());return int((p/'memory.max').read_text()),int((p/'memory.current').read_text())-max(0,int(s.get('file',0))-int(s.get('shmem',0)))
 p=p/'memory';s=dict(x.split()for x in(p/'memory.stat').read_text().splitlines());return int((p/'memory.limit_in_bytes').read_text()),int((p/'memory.usage_in_bytes').read_text())-int(s.get('total_cache',0))+int(s.get('total_shmem',0))
groups={}
for t in rd(HERE/'config.json')['tasks']:groups.setdefault((t['domain'],t['layer']),[]).append(t['kind'])
order=[('Science',8),('Logic',1),('Factuality',4),('Science',28),('Logic',51),('Factuality',36),('Science',29),('Factuality',39)]
assert set(order)==set(groups);active={};last=0;accept=None
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  p=Path('/proc')/str(self.pid)
  if not p.exists()or p.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):return 0 if (ROOT/self.task[0]/f'layer_{self.task[1]:02d}/DONE.json').exists()else 255
  cmd=p.joinpath('cmdline').read_bytes().split(b'\0');assert any(str(HERE/n).encode()in cmd for n in ['worker.py','worker_r2.py'])and self.task[0].encode()in cmd;return None
for p in ctl.glob('CLAIM_*.json'):
 row=rd(p);task=(row['domain'],row['layer'])
 if (ROOT/task[0]/f'layer_{task[1]:02d}/DONE.json').exists()or (ctl/('EXIT_'+task[0]+'_'+str(task[1])+'.json')).exists():continue
 proc=Adopted(row['pid'],task);assert proc.poll()is None,'Inspect missing owner';active[task]=dict(p=proc,log=None)
def need(task):
 d,l=task;p=ROOT/d/f'layer_{l:02d}/PHASE.json'
 if p.exists():return max(int(rd(p)['retained_input_bytes']*1.3)+900*2**20,1500*2**20)
 return 13*2**30 if d=='Science' else 2*2**30
while time.time()<rd(ROOT/'BUDGET.json')['deadline']-70:
 for task,v in list(active.items()):
  rc=v['p'].poll()
  if rc is not None:save(ctl/('EXIT_'+task[0]+'_'+str(task[1])+'.json'),dict(task=task,returncode=rc,time=time.time()));v['log'].close()if v['log']is not None else None;del active[task]
 done=[t for t in order if (ROOT/t[0]/f'layer_{t[1]:02d}/DONE.json').exists()]
 limit,working=memory();gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();total,used,util=map(float,gpu.split(','))
 if len(done)==8 and not active:
  if accept is None:
   log=(ROOT/'logs/accept.log').open('ab');accept=subprocess.Popen([sys.executable,str(HERE/'accept.py')],stdout=log,stderr=subprocess.STDOUT)
  if accept.poll() is not None:break
 if time.time()-last>6 and len(active)<5:
  for task in order:
   d,l=task;claim=ctl/('CLAIM_'+d+'_'+str(l)+'.json')
   if claim.exists() or task in done:continue
   reserved=sum(need(t)for t in active);want=need(task)
   if max(working,reserved)+want>limit-2*2**30 or used*2**20+min(want,3*2**30)>total*2**20-2*2**30:continue
   with (ctl/'queue.lock').open('a')as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if claim.exists():continue
    log=(ROOT/'logs'/(d+'_'+str(l)+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker_r2.py'),'fit',d,str(l)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    save(claim,dict(domain=d,layer=l,kinds=groups[task],pid=p.pid,time=time.time()));active[task]=dict(p=p,log=log);last=time.time();break
 save(ctl/'LIVE.json',dict(time=time.time(),done=len(done),total=8,active=[dict(domain=d,layer=l,pid=v['p'].pid)for(d,l),v in active.items()],host_limit=limit,host_working=working,gpu=gpu,acceptance_running=accept is not None))
 time.sleep(3)
save(ctl/'CONTROLLER_EXIT.json',dict(time=time.time(),done=len(done),accept_returncode=None if accept is None else accept.poll()))
