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

cfg=json.loads(Path('config.json').read_text())
procs={}
def spawn(dom,job):
 log=(root/'logs'/(dom+'_'+job+'.log')).open('ab')
 p=subprocess.Popen([sys.executable,'-u','train.py',dom,job],env=env,stdout=log,stderr=subprocess.STDOUT)
 procs[p]=(dom,job)
 log.close()
def claim(dom,job):
 try:(root/dom/('claim'+job)).mkdir()
 except FileExistsError:return False
 (root/dom/('claim'+job)/'owner').write_text(slot)
 return True
order=[34,47,48,32,35,46,49]+[i for i in range(1,65)if i not in [34,47,48,32,35,46,49]]
todo={d:[i for i in order]for d in ds}
sizes={'Science':(5.5,5.6),'Logic':(5.4,2.3),'Factuality':(3.6,1.7)}
while time.time()<deadline-112:
 for w,(dom,tag) in list(procs.items()):
  if w.poll()!=None:
   print('EXIT',dom,tag,w.returncode,flush=True);del procs[w]
   if w.returncode:(root/'control'/('error_'+dom+'_'+tag)).write_text(str(w.returncode))
 if prep.poll() not in (None,0):raise RuntimeError('source cache')
 mem,cpu,gpu=measure()
 counts={d:len(list((root/d).glob('*/frozen.json'))) for d in ds}
 rem={d:64-sum(1 for p in (root/d).glob('claim*') if p.name[5:].isdigit())for d in ds}
 live={d:sum(j==d for j,t in procs.values())for d in ds}
 print('PROGRESS',counts,rem,live,round(mem,1),cpu,round(gpu,1),flush=True)
 if all((root/d/'result.json').exists()for d in ds):break
 if not procs and not any(rem.values()):
  if all((root/d/'claimfinish').exists()for d in ds):break
 busy=sum(sizes[d][1] for d,t in procs.values());host=sum(sizes[d][0] for d,t in procs.values())
 if 'caps' not in globals():caps=(mem,gpu)
 def fits(d):return (prep.poll()==0 or d!='Science') and min(mem,caps[0]-host)>sizes[d][0]+1.8 and min(gpu,caps[1]-busy)>sizes[d][1]+1.25
 eligible=[d for d in ds if fits(d)]
 if len(procs)<min(12,max(2,int(cpu*1.25))) and eligible:
  for d in eligible:
   if not (root/d/'ready.json').exists() and claim(d,'prepare'):
    spawn(d,'prepare');break
   if counts[d]==64 and claim(d,'finish'):
    spawn(d,'finish');break
  else:
   if time.time()<deadline-175:
    for d in sorted(eligible,key=lambda j:-rem[j]*(3.0 if j=='Science' else 1)/(1+live[j])**1.5):
     if not rem[d] or not (root/d/'ready.json').exists():continue
     while todo[d]:
      j=str(todo[d].pop(0))
      if claim(d,j):spawn(d,j);break
     else:continue
     break
 time.sleep(2)
for w in list(procs):w.wait()
print('DRAINED',flush=True)
