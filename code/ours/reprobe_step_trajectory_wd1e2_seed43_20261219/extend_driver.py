import sys,os,time,subprocess,json,fcntl
from pathlib import Path
root=Path('/workspace/qwen_relation/results')/Path.cwd().name
slot=sys.argv[1]
deadline=json.loads((root/'BUDGET.json').read_text())['deadline']
def measure():
 mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
 cpu=len(os.sched_getaffinity(0))
 try:
  top=Path('/sys/fs/cgroup')
  mx=(top/'memory.max').read_text().strip()
  if mx!='max':mem=min(mem,(int(mx)-int(dict(line.split() for line in (top/'memory.stat').read_text().splitlines())['anon']))/2**30)
  a,b=(top/'cpu.max').read_text().split()
  if a!='max':cpu=min(cpu,float(a)/float(b))
 except OSError:
  try:
   mem=min(mem,(int((top/'memory/memory.limit_in_bytes').read_text())-int(dict(line.split() for line in (top/'memory/memory.stat').read_text().splitlines())['rss']))/2**30)
   q=int((top/'cpu/cpu.cfs_quota_us').read_text())
   if q>0:cpu=min(cpu,q/int((top/'cpu/cpu.cfs_period_us').read_text()))
  except OSError:pass
 gpu=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0])/1024
 return mem,cpu,gpu

env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
subprocess.run([sys.executable,'-c','import events;events.gate()'],check=True,env=env)
ds=['Science','Logic','Factuality']
for dom in ds:(root/dom).mkdir(exist_ok=True)
def launch(args):
 return subprocess.Popen([sys.executable,'-u']+args,env=env)
prep=launch(['source_cache.py',slot])
procs={};finished=set();i=0
while time.time()<deadline-112:
 for w,(dom,tag) in list(procs.items()):
  if w.poll()!=None:
   print('EXIT',dom,tag,w.returncode,flush=True);del procs[w]
   if not w.returncode:
    from prune import prune
    prune()
   if w.returncode:print('WORKER_ERROR',dom,tag,flush=True)
 mem,cpu,gpu=measure()
 counts={d:len(list((root/d).glob('*/frozen.json'))) for d in ds}
 rem={d:64-len(list((root/d).glob('claim*'))) for d in ds}
 live={d:sum(j==d for j,t in procs.values()) for d in ds}
 print('PROGRESS',counts,rem,live,mem,cpu,gpu,flush=True)
 for d in ds:
  if counts[d]==64 and not (root/d/"result.json").exists() and d not in finished and gpu>(5 if d=="Science" else 3) and mem>4:
   finished.add(d)
   try:(root/d/'select').mkdir()
   except FileExistsError:continue
   procs[launch(['train.py',d,'finish'])]=(d,'finish');break
 else:
  if prep.poll() not in (None,0):raise RuntimeError('source cache')
  if not procs and max(rem.values())==0:break
  if len(procs)<min(3,max(1,int(cpu))) and gpu>3 and mem>6 and time.time()<deadline-275:
   avail=[d for d in ds if rem[d]>0 and gpu>dict(Science=9,Logic=8,Factuality=7)[d] and (d!='Science' or (prep.poll()==0 and mem>36 and live[d]<1))]
   if avail:
    dom=max(avail,key=lambda d:rem[d]*(5 if d=='Science' else 1)/(1+live[d])**1.7)
    tag=slot+'_retry2_'+str(i);i+=1
    procs[launch(['train.py',dom,tag])]=(dom,tag)
 time.sleep(2)
print('DRAINED',flush=True)
