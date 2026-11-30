"""Two existing cards, two independent structural arms, disjoint refill and once TEST."""
import os,sys,time,json,subprocess,fcntl,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;SLOT=sys.argv[1];CTL=ROOT/'control';CTL.mkdir(exist_ok=True)
ROOTS={'step':ROOT,'prefix':ROOT.parent/'simple_streaming_learnable_prefix_step_attention_seed43_20261130'}
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
def put(path,value):
 temp=path.with_suffix('.'+SLOT+'.pending');temp.write_text(json.dumps(value));temp.replace(path)
def memory():
 p=Path('/sys/fs/cgroup')
 if(p/'memory.current').exists():
  stat=dict(line.split()for line in(p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.current').read_text())-max(0,int(stat.get('file',0))-int(stat.get('shmem',0)))),int((p/'memory.max').read_text())
 p=p/'memory';stat=dict(line.split()for line in(p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.usage_in_bytes').read_text())-max(0,int(stat.get('total_cache',stat.get('cache',0)))-int(stat.get('total_shmem',stat.get('shmem',0))))),int((p/'memory.limit_in_bytes').read_text())
def quota():
 p=Path('/sys/fs/cgroup')
 if(p/'cpu.max').exists():
  q,period=(p/'cpu.max').read_text().split();return os.cpu_count()if q=='max'else float(q)/float(period)
 p=p/'cpu';q=float((p/'cpu.cfs_quota_us').read_text());return os.cpu_count()if q<0 else q/float((p/'cpu.cfs_period_us').read_text())
def worker_path(root):return root/'code/worker_v3.py'

def folder(key):
 kind,arm,d,l=key;base=ROOTS[arm]/d/'SimpleStreaming';return base/f'layer_{l:02d}'if kind=='fit'else base
def complete(key):return(folder(key)/('DONE.json'if key[0]=='fit'else'TEST_COMPLETE.json')).exists()
def lockpath(key):return folder(key)/('.dispatch.lock'if key[0]=='fit'else'.test.dispatch.lock')
def lockfile(path):
 for attempt in range(20):
  try:return path.open('r+')
  except FileNotFoundError:
   try:return path.open('a')
   except FileExistsError:time.sleep(.05)
 raise RuntimeError('Shared lock visibility failed: '+str(path))
def logpath(key):
 kind,arm,d,l=key;name=f'{d}.L{l:02d}.slot{SLOT}.log'if kind=='fit'else f'{d}.frozen_TEST.slot{SLOT}.log';return ROOTS[arm]/'logs'/name
class Adopted:
 def __init__(self,pid):self.pid=pid;self.returncode=None
 def poll(self):
  try:state=(Path('/proc')/str(self.pid)/'stat').read_text().split()[2]
  except FileNotFoundError:state='Z'
  if state=='Z':self.returncode=0;return 0
  return None
def adopt():
 result={}
 for proc in Path('/proc').glob('[0-9]*'):
  try:
   args=proc.joinpath('cmdline').read_text().split('\0')
   for arm,root in ROOTS.items():
    candidates=[str(root/'code/worker.py'),str(worker_path(root))];found=[w for w in candidates if w in args]
    if not found:continue
    worker=found[0];i=args.index(worker);op=args[i+1];d=args[i+2]
    if op not in ['fit','finalize']or d not in ['Logic','Factuality']:continue
    key=('fit'if op=='fit'else'test',arm,d,int(args[i+3])if op=='fit'else 0)
    if complete(key):continue
    lock=lockfile(lockpath(key))
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    result[key]=(Adopted(int(proc.name)),lock,logpath(key).open('a'))
  except(FileNotFoundError,ProcessLookupError,ValueError,IndexError):continue
 return result
for arm,root in ROOTS.items():
 gate=json.loads((root/'reports/MODEL_GATE.json').read_text());assert gate['status']=='PASS';assert gate['worker_SHA256']==__import__('hashlib').sha256(worker_path(root).read_bytes()).hexdigest();assert gate['split_SHA256']=='61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac'
with(CTL/f'pipeline_{SLOT}.lock').open('a')as owner:
 fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);active=adopt();started=time.time()
 while True:
  failed=[]
  for key,(process,lock,log)in list(active.items()):
   if process.poll()is None:continue
   log.close();lock.close();del active[key]
   if not complete(key):
    item={'key':key,'exit':process.returncode,'time':time.time()};put(folder(key)/'FAILED.json',item);failed.append(item)
  if failed:put(CTL/f'PIPELINE_FAILED_{SLOT}.json',failed);raise SystemExit(1)
  jobs=[]
  for arm,root in ROOTS.items():
   for d in ['Logic','Factuality']:
    key=('test',arm,d,0)
    if all(complete(('fit',arm,d,l))for l in range(1,65))and not complete(key)and not(folder(key)/'FAILED.json').exists():jobs.append(key)
  jobs += [('fit',arm,d,l)for l in range(1,65)for d in ['Logic','Factuality']for arm in ROOTS if not complete(('fit',arm,d,l))and not(folder(('fit',arm,d,l))/'FAILED.json').exists()]
  if not jobs and not active:break
  used,limit=memory();free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','));peaks={};raw_peaks={}
  for arm,root in ROOTS.items():
   for d in ['Logic','Factuality']:
    stats=[]
    for file in(root/d/'SimpleStreaming').glob('layer_*/RESOURCE_PROFILE.json'):
     try:
      v=json.loads(file.read_text())
      if v.get('runtime_worker_SHA256')==__import__('hashlib').sha256(worker_path(root).read_bytes()).hexdigest():stats.append(v)
     except(OSError,ValueError):pass
    raw_peaks[(arm,d)]=max([v.get('gpu_peak_allocated_bytes',v['gpu_peak_bytes'])for v in stats],default=0)/2**20
    peaks[(arm,d)]=(1.08*max([v.get('gpu_peak_allocated_bytes',v['gpu_peak_bytes'])for v in stats],default=((17.5 if d=='Logic'else 8.)if arm=='step'else(2.5 if d=='Logic'else 2.))*2**30)/2**20+350,max([v['host_peak_bytes']for v in stats],default=(6. if arm=='step'else 4.)*2**30))
  reserved=sum(max(peaks[(k[1],k[2])][0],12.*1024 if k[1]=='prefix'and(folder(k)/'EXECUTED_RUNTIME.V1.json').exists()else 0)for k in active);ram_reserved=sum(peaks[(k[1],k[2])][1]for k in active)
  if (CTL/'ADMISSION_READY_V2.json').exists()and used<.76*limit and len(active)<max(1,int(quota()))and shutil.disk_usage('/tmp').free>8*2**30:
   for key in jobs:
    if key in active:continue
    kind,arm,d,l=key;gpu,ram=peaks[(arm,d)]
    large_alone=not active and gpu>.97*total and raw_peaks[(arm,d)]>0
    if large_alone:
     raw=raw_peaks[(arm,d)];gpu=raw*1.03+256
    if SLOT in ['2','3']and any(k[0]=='fit'and k[1]=='step'and k[2]=='Logic'for k in jobs)and not any(k[0]=='fit'and k[1]=='step'and k[2]=='Logic'for k in active)and not(kind=='fit'and arm=='step'and d=='Logic'):continue
    if free<gpu+(256 if large_alone else 650)or(reserved+gpu>(.985 if large_alone else .97)*total)or used+ram>.84*limit or ram_reserved+ram>.84*limit:continue
    target=folder(key);target.mkdir(parents=True,exist_ok=True);lock=lockfile(lockpath(key))
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    if complete(key):lock.close();continue
    if kind=='test'and(target/'TEST_STARTED.json').exists():lock.close();put(CTL/f'PIPELINE_FAILED_{SLOT}.json',{'key':key,'reason':'Started TEST must be inspected, never replayed'});raise SystemExit(1)
    put(target/'EXECUTED_RUNTIME.V3.json',{'worker_SHA256':__import__('hashlib').sha256(worker_path(ROOTS[arm]).read_bytes()).hexdigest(),'runtime':'worker_v3.py','time':time.time(),'slot':SLOT});log=logpath(key).open('a');args=[sys.executable,'-u',str(worker_path(ROOTS[arm])),'fit'if kind=='fit'else'finalize',d]+([str(l)]if kind=='fit'else[]);process=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);active[key]=(process,lock,log);break
  put(CTL/f'PIPELINE_LIVE_{SLOT}.json',{'time':time.time(),'elapsed':time.time()-started,'active':[{'kind':k[0],'arm':k[1],'domain':k[2],'layer':k[3],'PID':v[0].pid}for k,v in active.items()],'completed':{arm:{d:sum(complete(('fit',arm,d,l))for l in range(1,65))for d in ['Logic','Factuality']}for arm in ROOTS},'RAM_used':used,'RAM_limit':limit,'GPU_free_MiB':free})
  time.sleep(1)
 put(CTL/f'PIPELINE_COMPLETE_{SLOT}.json',{'time':time.time()})
