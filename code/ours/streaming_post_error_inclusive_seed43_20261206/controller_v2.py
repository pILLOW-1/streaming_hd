"""Finite shared queue: independent layer ownership, measured resource admission."""
import os,sys,time,json,subprocess,fcntl,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206');ctl=ROOT/'control';slot=int(sys.argv[1])
def rd(p):return json.loads(p.read_text())
def save(p,v):
 q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def memory():
 p=Path('/sys/fs/cgroup')
 if(p/'memory.max').exists():
  value=(p/'memory.max').read_text().strip();limit=int(value)if value!='max'else int(os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'));s=dict(x.split()for x in(p/'memory.stat').read_text().splitlines());used=int((p/'memory.current').read_text());return limit,used-int(s.get('file',0))+int(s.get('shmem',0))
 p=p/'memory';s=dict(x.split()for x in(p/'memory.stat').read_text().splitlines());return int((p/'memory.limit_in_bytes').read_text()),int((p/'memory.usage_in_bytes').read_text())-int(s.get('total_cache',0))+int(s.get('total_shmem',0))
def cpu():
 p=Path('/sys/fs/cgroup')
 if(p/'cpu.max').exists():
  q,period=(p/'cpu.max').read_text().split();s=dict(x.split()for x in(p/'cpu.stat').read_text().splitlines());return float(q)/float(period)if q!='max'else os.cpu_count(),int(s['usage_usec'])/1e6
 p=p/'cpu';q=int((p/'cpu.cfs_quota_us').read_text());return q/int((p/'cpu.cfs_period_us').read_text())if q>0 else os.cpu_count(),int(Path('/sys/fs/cgroup/cpuacct/cpuacct.usage').read_text())/1e9
def signal_exit(sig,frame):
 save(ctl/f'CONTROLLER_SIGNAL_{slot}.json',dict(time=time.time(),signal=sig,pid=os.getpid()));raise SystemExit(128+sig)
for sig in [signal.SIGHUP,signal.SIGTERM]:signal.signal(sig,signal_exit)
active={};previous=time.time();quota,oldcpu=cpu();last_admit=0;history=[]
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  p=Path('/proc')/str(self.pid)
  if p.exists():
   text=(p/'stat').read_text().split(') ',1)[1]
   if not text.startswith('Z'):return None
   return int(text.split()[-1])>>8
  d,l,k=self.task['domain'],self.task['level'],self.task['layer'];a=self.task['action'];base=ROOT/d/l
  target=base/f'layer_{k:02d}/DONE.json'if a=='fit'else base/('FROZEN.json'if a=='freeze'else'TEST_COMPLETE.json'if a=='finalize'else'INDEPENDENT_ACCEPTANCE.json')
  return 0 if target.exists()else 255
for claim in ctl.glob('CLAIM_*.json'):
 if claim.name.count('.')!=1:continue
 try:v=rd(claim)
 except FileNotFoundError:continue
 if v['slot']!=slot:continue
 key=claim.stem[6:]
 if(ctl/('EXIT_'+key+'.json')).exists():continue
 task=v['task'];proc=Adopted(v['pid'],task);rc=proc.poll()
 if rc is not None:
  save(ctl/('EXIT_'+key+'.json'),dict(task=task,slot=slot,returncode=rc,time=time.time(),adopted_completed=True));continue
 cmd=Path('/proc',str(proc.pid),'cmdline').read_bytes();assert str(HERE).encode()in cmd and task['domain'].encode()in cmd
 # Existing old builders retain their original conservative reservation until done.
 active[key]=dict(p=proc,task=task,host=(24 if task['domain']=='Science'else 2)*2**30,gpu=(8 if task['domain']=='Science'else 1)*2**30,log=None)
save(ctl/f'ADOPTION_{slot}.json',dict(time=time.time(),workers=[dict(pid=v['p'].pid,task=v['task'])for v in active.values()],worker_signals_sent=0))
while time.time()<rd(ROOT/'BUDGET.json')['deadline']-90:
 for key,v in list(active.items()):
  rc=v['p'].poll()
  if rc is not None:
   save(ctl/('EXIT_'+key+'.json'),dict(task=v['task'],slot=slot,returncode=rc,time=time.time()));v['log'].close()if v['log']is not None else None;del active[key]
 now=time.time();quota,usedcpu=cpu();fraction=(usedcpu-oldcpu)/max(.001,now-previous)/quota;oldcpu=usedcpu;previous=now;limit,working=memory()
 total,used,util=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
 tasks=[];completed=0;accepted=[]
 for d in ['Science','Logic','Factuality']:
  for level in ['step','prefix']:
   base=ROOT/d/level;done=sum((base/f'layer_{l:02d}/DONE.json').exists()for l in range(1,65));completed+=done
   if(base/'INDEPENDENT_ACCEPTANCE.json').exists():accepted.append(d+'.'+level)
   if level=='prefix'and not(ROOT/d/'step/FROZEN.json').exists():continue
   if done==64 and not(base/'FROZEN.json').exists():tasks.append(dict(action='freeze',domain=d,level=level,layer=0))
   if(base/'FROZEN.json').exists()and not(base/'TEST_COMPLETE.json').exists():tasks.append(dict(action='finalize',domain=d,level=level,layer=0))
   if(base/'TEST_COMPLETE.json').exists()and not(base/'INDEPENDENT_ACCEPTANCE.json').exists():tasks.append(dict(action='accept',domain=d,level=level,layer=0))
 for l in range(1,65):
  for d in ['Science','Logic','Factuality']:
   for level in ['step','prefix']:
    if level=='prefix'and not(ROOT/d/'step/FROZEN.json').exists():continue
    if not(ROOT/d/level/f'layer_{l:02d}/DONE.json').exists():tasks.append(dict(action='fit',domain=d,level=level,layer=l))
 if len(accepted)==6 and not active:break
 if now-last_admit>2 and len(active)<max(1,min(12,int(quota)))and(not active or fraction<.88):
  with(ctl/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for t in tasks:
    d,level,l=t['domain'],t['level'],t['layer'];key='_'.join(map(str,[t['action'],d,level,l]));claim=ctl/('CLAIM_'+key+'.json')
    if claim.exists():continue
    # Pool construction is host-heavy; subsequent Prefix fits reuse immutable pooled banks.
    uncached=not(ROOT/'features'/d/f'layer_{l:02d}'/'val.READY.json').exists()if l else False
    host=(12 if uncached and d=='Science'else 7 if d=='Science'else 2)*2**30;gpu=(7 if d=='Science'else 1)*2**30
    reserved_host=sum(v['host']for v in active.values());reserved_gpu=sum(v['gpu']for v in active.values())
    if max(working,reserved_host)+host>limit-3*2**30 or max(used*2**20,reserved_gpu)+gpu>total*2**20-2*2**30:continue
    log=(ROOT/'logs'/(key+'.log')).open('ab');script='accept.py'if t['action']=='accept'else'worker.py';args=[sys.executable,'-u',str(HERE/script)]
    args+=([d,level]if t['action']=='accept'else[t['action'],d,level]+([str(l)]if l else[]))
    p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    save(claim,dict(slot=slot,pid=p.pid,task=t,time=now));active[key]=dict(p=p,task=t,host=host,gpu=gpu,log=log);last_admit=now;history.append(dict(time=now,task=t,workers=len(active),cpu_fraction=fraction,gpu_used_MiB=used,host_working=working));break
 save(ctl/f'LIVE_{slot}.json',dict(time=now,done=completed,accepted=accepted,active=[dict(task=v['task'],pid=v['p'].pid)for v in active.values()],cpu_quota=quota,cpu_fraction=fraction,host_limit=limit,host_working=working,gpu_total_MiB=total,gpu_used_MiB=used,gpu_utilization=util,admissions=history[-12:]))
 time.sleep(3)
save(ctl/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time(),done=completed,accepted=accepted))
