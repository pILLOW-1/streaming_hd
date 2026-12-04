"""Disjoint layer queue with measured admission and automatic refill."""
import os,sys,time,json,fcntl,subprocess,shutil,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/science_hami_trajectory_batch_seed43_20261204');SLOT=sys.argv[1];MODE=os.environ.get('SCIENCE_INPUT_MODE','resident');assert MODE in ['hybrid','resident']
READER_SHA=hashlib.sha256((HERE/'reader_host.py').read_bytes()).hexdigest()
CTL=ROOT/'control';LOG=ROOT/'logs';ARM=ROOT/'Science/HaMIStepPreviousStateTrajectoryBatch'
def put(path,obj):
 p=path.with_suffix('.'+SLOT+'.pending');p.write_text(json.dumps(obj));p.replace(path)
def done(layer):return (ARM/f'layer_{layer:02d}/DONE.json').exists()
def memory():
 c=Path('/sys/fs/cgroup')
 if (c/'memory.current').exists():
  st=dict(l.split() for l in (c/'memory.stat').read_text().splitlines());return max(0,int((c/'memory.current').read_text())-max(0,int(st.get('file',0))-int(st.get('shmem',0)))),int((c/'memory.max').read_text())
 c=c/'memory';st=dict(l.split() for l in (c/'memory.stat').read_text().splitlines());return int((c/'memory.usage_in_bytes').read_text())-int(st.get('total_cache',0)),int((c/'memory.limit_in_bytes').read_text())
with (CTL/f'controller_{SLOT}.lock').open('a') as owner:
 fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);active={};pending=None
 while True:
  for layer,(p,lock,log) in list(active.items()):
   if p.poll() is None:continue
   log.close();lock.close();del active[layer]
   if not done(layer):put(CTL/f'FAILED_{SLOT}.json',dict(layer=layer,exit=p.returncode));raise SystemExit(1)
  cache=Path('/opt/science_layer_cache')
  # Only disposable local duplicates of completed fits are retired. NAS and
  # original producer-node feature sources are never cleanup targets.
  for d in cache.glob('layer_*'):
   layer=int(d.name.split('_')[1])
   if done(layer) and layer not in active and (pending is None or pending[0]!=layer):
    assert d.resolve().parent==cache.resolve() and not d.is_symlink()
    if (d/'READY.json').exists():shutil.copy2(d/'READY.json',ROOT/'reports'/f'LOCAL_CACHE_RETIRED_{SLOT}_{layer:02d}.json')
    shutil.rmtree(d)
  rows=[]
  for f in ARM.glob('layer_*/RESOURCE_PROFILE.json'):
   try:
    profile=json.loads(f.read_text())
    if profile.get('execution_mode')==MODE and profile.get('runtime_reader_SHA256')==READER_SHA:rows.append(profile)
   except (OSError,ValueError):pass
  peakGPU=max([r.get('gpu_peak_allocated_bytes',r['gpu_peak_bytes'])/2**20 for r in rows],default=(11*1024 if MODE=='hybrid' else 23*1024))+(512 if MODE=='hybrid' else 128)
  peakRAM=max([r['host_peak_bytes'] for r in rows],default=(25*2**30 if MODE=='hybrid' else 32*2**30))
  free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
  used,limit=memory();cg=Path('/sys/fs/cgroup/cpu.max');quota=4
  if cg.exists():
   q,p=cg.read_text().split();quota=os.cpu_count() if q=='max' else max(1,int(q)//int(p))
  if pending is None and len(active)<=1 and used+2*2**30<.9*limit:
   cached=[int(d.name.split('_')[1]) for d in cache.glob('layer_*') if (d/'READY.json').exists()]
   cached += [int(d.name.split('_')[1]) for d in Path('/opt/science_packed_cache').glob('layer_*') if (d/'READY.json').exists() or (d/'BUILDING.json').exists()]
   for layer in sorted(range(1,65),key=lambda l:(l not in cached,l)):
    if done(layer) or layer in active:continue
    leaf=ARM/f'layer_{layer:02d}';leaf.mkdir(parents=True,exist_ok=True);lock=(leaf/'.dispatch.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    if done(layer):lock.close();continue
    stage=None;log=None
    if False: # Direct verified NAS reads; no raw prefetch stalls.
     log=(LOG/f'prefetch_L{layer:02d}.slot{SLOT}.log').open('a')
     stage=subprocess.Popen([sys.executable,str(cache/'prefetch.py'),str(HERE),str(layer)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    pending=(layer,lock,stage,log);break
  if pending is not None and pending[2] is not None and pending[2].poll() is not None:
   layer,lock,stage,log=pending;log.close()
   if stage.returncode!=0:put(CTL/f'FAILED_{SLOT}.json',dict(layer=layer,prefetch_exit=stage.returncode));raise SystemExit(1)
   assert (cache/f'layer_{layer:02d}'/'READY.json').exists()
   pending=(layer,lock,None,None)
  if free>peakGPU+256 and (len(active)+1)*peakGPU<.985*total and used+peakRAM<.9*limit and len(active)<quota and (rows or not active):
   if pending is not None and pending[2] is None:
    layer,lock,_,_=pending;pending=None
    log=(LOG/f'L{layer:02d}.slot{SLOT}.log').open('a')
    p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),'fit','Science',str(layer)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,SCIENCE_INPUT_MODE=MODE))
    active[layer]=(p,lock,log)
  count=sum(done(l) for l in range(1,65))
  put(CTL/f'LIVE_{SLOT}.json',dict(time=time.time(),active=[dict(layer=l,PID=v[0].pid) for l,v in active.items()],pending_cache_layer=None if pending is None else pending[0],completed=count,GPU_free_MiB=free,GPU_total_MiB=total,RAM_used=used,RAM_limit=limit,admission_peak_GPU_MiB=peakGPU,admission_peak_RAM=peakRAM))
  if count==64 and not active:break
  time.sleep(2)
 if SLOT=='0':subprocess.run([sys.executable,'-u',str(HERE/'worker.py'),'finalize','Science'],check=True)
 put(CTL/f'COMPLETE_{SLOT}.json',dict(time=time.time()))
