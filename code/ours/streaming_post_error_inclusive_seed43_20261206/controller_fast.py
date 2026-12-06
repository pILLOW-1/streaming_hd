import os,sys,time,json,subprocess,fcntl
from pathlib import Path
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206');B=R/'Science/prefix';C=R/'control/round2';C.mkdir(exist_ok=True);slot=int(sys.argv[1]);deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
def rd(p):return json.loads(p.read_text())
def save(p,x):
 q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(x));q.replace(p)
class Existing:
 def __init__(self,pid,layer):self.pid=pid;self.layer=layer
 def poll(self):
  p=Path('/proc',str(self.pid),'stat')
  try:
   if not p.read_text().split(') ',1)[1].startswith('Z'):return None
  except FileNotFoundError:pass
  return 0 if(B/f'layer_{self.layer:02d}/DONE.json').exists()else 255
active={}
for f in C.glob('CLAIM_fit_Science_prefix_*.json'):
 if f.name.count('.')!=1:continue
 try:v=rd(f)
 except FileNotFoundError:continue
 l=v['task']['layer']
 if v['slot']==slot and not(B/f'layer_{l:02d}/DONE.json').exists()and not(C/('EXIT_fit_Science_prefix_'+str(l)+'.json')).exists():
  p=Existing(v['pid'],l)
  if p.poll()is None:active[l]=p
mem=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip());capacity=4 if mem>30000 else 3
while time.time()<deadline-18:
 for l,p in list(active.items()):
  rc=p.poll()
  if rc is not None:save(C/('EXIT_fit_Science_prefix_'+str(l)+'.json'),dict(returncode=rc,slot=slot,task=dict(action='fit',domain='Science',level='prefix',layer=l),time=time.time()));del active[l]
 done=[l for l in range(1,65)if(B/f'layer_{l:02d}/DONE.json').exists()]
 if len(done)==64:
  with(C/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   f=C/'FAST_FINAL_SCIENCE_PREFIX.json'
   if not f.exists()and not(B/'INDEPENDENT_ACCEPTANCE.json').exists():
    cmd=f'{sys.executable} {S/"worker.py"} freeze Science prefix && {sys.executable} {S/"worker.py"} finalize Science prefix && {sys.executable} {S/"accept.py"} Science prefix';log=(R/'logs/FAST_FINAL_SCIENCE_PREFIX.log').open('ab');p=subprocess.Popen(['bash','-lc',cmd],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);save(f,dict(slot=slot,pid=p.pid,time=time.time()))
  if(B/'INDEPENDENT_ACCEPTANCE.json').exists():break
 if time.time()<deadline-35 and len(active)<capacity:
  with(C/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for l in range(1,65):
    claim=C/('CLAIM_fit_Science_prefix_'+str(l)+'.json')
    if l in done or claim.exists():continue
    if len(active)>=capacity:break
    log=(R/'logs'/f'fast_fit_Science_prefix_{l}.log').open('ab');p=subprocess.Popen([sys.executable,'-u',str(S/'worker.py'),'fit','Science','prefix',str(l)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'});save(claim,dict(slot=slot,pid=p.pid,task=dict(action='fit',domain='Science',level='prefix',layer=l),time=time.time()));active[l]=p
 save(C/f'FAST_LIVE_{slot}.json',dict(time=time.time(),done=len(done),active=[dict(layer=l,pid=p.pid)for l,p in active.items()],capacity=capacity))
 time.sleep(.5)
