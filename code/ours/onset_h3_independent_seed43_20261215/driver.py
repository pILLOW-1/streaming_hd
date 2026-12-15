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
  if mx!='max':mem=min(mem,(int(mx)-int((top/'memory.current').read_text()))/2**30)
  a,b=(top/'cpu.max').read_text().split()
  if a!='max':cpu=min(cpu,float(a)/float(b))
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
while time.time()<deadline-115:
 for w,(dom,key) in list(procs.items()):
  if w.poll()!=None:
   print('EXIT',dom,key,w.returncode,flush=True);del procs[w]
   if w.returncode:raise RuntimeError((dom,key,w.returncode))
 if prep.poll() not in (None,0):raise RuntimeError('source cache')
 mem,cpu,gpu=measure();avail=[];todo=[];counts={}
 for dom in ds:
  r=root/dom
  if (r/'result.json').exists():continue
  ph='H3ind' if (r/'Step/selected.json').exists() else 'Step'
  dr=r/ph;dr.mkdir(exist_ok=True)
  n=len(list(dr.glob('*/frozen.json')));left=64-len(list(dr.glob('claim*')))
  counts[dom]=[ph,n,left]
  if dom=='Science' and prep.poll()!=0:continue
  if n==64 and not (dr/'select').exists():todo.append((dom,ph))
  if left>0:
   live=sum(d==dom for d,k in procs.values())
   avail.append((left*(3 if dom=='Science' else 1)/(1+live)**1.6,dom,ph))
 print('PROGRESS',counts,mem,cpu,gpu,len(procs),flush=True)
 if not counts and not procs:break
 if len(procs)<min(7,max(1,int(cpu))) and gpu>3 and mem>5:
  if todo:
   dom,ph=todo[0]
   try:(root/dom/ph/'select').mkdir()
   except FileExistsError:continue
   procs[launch(['train.py',dom,'finish',ph])]=(dom,ph+'_finish')
  elif avail and time.time()<deadline-175:
   _,dom,ph=max(avail);tag=slot+'_'+str(i);i+=1
   procs[launch(['train.py',dom,tag,ph])]=(dom,tag)
 if not procs and not avail and not todo and prep.poll()==0 and all((root/d/'Step/selected.json').exists() for d in ds):break
 time.sleep(5)
print('DRAINED',flush=True)
