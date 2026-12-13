import sys,os,time,subprocess,json,fcntl
from pathlib import Path
root=Path('/workspace/qwen_relation/results')/Path.cwd().name
dom=sys.argv[1];out=root/dom;out.mkdir(exist_ok=True)
lock=(out/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
def start(i):
 return subprocess.Popen([sys.executable,'-u','train.py',dom,str(i)],env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
workers=[start(0)]
while True:
 done=len(list(out.glob('*/frozen.json')))
 if all(w.poll()!=None for w in workers):break
 mem,cpu,gpu=measure()
 if done>0 and len(workers)<min(4,int(cpu//2)) and mem>8 and gpu>5 and done<60 and time.time()<deadline-200:
  workers.append(start(len(workers)))
 print('DEPTH',done,len(workers),mem,cpu,gpu,flush=True)
 time.sleep(7)
if len(list(out.glob('*/frozen.json')))==63 and time.time()<deadline-105:
 subprocess.run([sys.executable,'-u','train.py',dom,'finish'],check=True)
else:print('STOPPED', [w.returncode for w in workers])
