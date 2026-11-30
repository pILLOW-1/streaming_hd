"""Two-card shared queue: atomic disjoint claims, resource admission, full-state resume."""
import os,sys,time,json,subprocess,fcntl,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;SLOT=sys.argv[1]
LOG=ROOT/'logs';LOG.mkdir(exist_ok=True);CTL=ROOT/'control';CTL.mkdir(exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def mem():
    p=Path('/sys/fs/cgroup')
    if (p/'memory.current').exists():
        d=dict(l.split()for l in(p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.current').read_text())-max(0,int(d.get('file',0))-int(d.get('shmem',0)))),int((p/'memory.max').read_text())
    p=p/'memory';d=dict(l.split()for l in(p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.usage_in_bytes').read_text())-max(0,int(d.get('total_cache',d.get('cache',0)))-int(d.get('total_shmem',d.get('shmem',0))))),int((p/'memory.limit_in_bytes').read_text())
def cpu_quota():
    base=Path('/sys/fs/cgroup')
    if (base/'cpu.max').exists():
        quota,period=(base/'cpu.max').read_text().split()
        return os.cpu_count() if quota=='max' else float(quota)/float(period)
    group=base/'cpu';quota=float((group/'cpu.cfs_quota_us').read_text());period=float((group/'cpu.cfs_period_us').read_text())
    return os.cpu_count() if quota<0 else quota/period

def put(p,v):
    q=p.with_suffix('.'+SLOT+'.pending');q.write_text(json.dumps(v));q.replace(p)
def done(d,l):return(ROOT/d/'SimpleStreaming'/f'layer_{l:02d}'/'DONE.json').exists()

def lockfile(path):
    for attempt in range(20):
        try:return path.open('r+')
        except FileNotFoundError:
            try:return path.open('a')
            except FileExistsError:time.sleep(.05)
    raise RuntimeError('Shared lock file visibility did not converge: '+str(path))

class AdoptedProcess:
    def __init__(self,pid):self.pid=pid;self.returncode=None
    def poll(self):
        try:state=(Path('/proc')/str(self.pid)/'stat').read_text().split()[2]
        except FileNotFoundError:state='Z'
        if state=='Z':self.returncode=0;return 0
        return None

def adopt_existing():
    found={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cmd=proc.joinpath('cmdline').read_text().split('\0')
            if str(HERE/'worker.py') not in cmd:continue
            i=cmd.index(str(HERE/'worker.py'))
            if cmd[i+1]!='fit':continue
            domain,layer=cmd[i+2],int(cmd[i+3]);key=(domain,layer)
            if domain not in ['Logic','Factuality'] or done(domain,layer):continue
            folder=ROOT/domain/'SimpleStreaming'/f'layer_{layer:02d}'
            lock=lockfile(folder/'.dispatch.lock')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lock.close();continue
            log=(LOG/f'{domain}.L{layer:02d}.slot{SLOT}.log').open('a')
            found[key]=(AdoptedProcess(int(proc.name)),lock,log)
        except (FileNotFoundError,ProcessLookupError,ValueError,IndexError):continue
    return found

with (CTL/('controller_'+SLOT+'.lock')).open('a')as owner:
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);active=adopt_existing();start=time.time();fail=[]
    while True:
        for key,(p,lock,log)in list(active.items()):
            if p.poll() is None:continue
            log.close();lock.close();del active[key]
            if not done(*key):fail.append(dict(domain=key[0],layer=key[1],exit=p.returncode))
            else:
                # Only this run's derived temporary CPU buffers; immutable source shards stay on the volume.
                cache=Path('/tmp/simple_streaming_relation_c_memory_r16_k4_seed43_20261130')/key[0]/f'layer_{key[1]:02d}'
                if cache.exists():
                    assert str(cache.resolve()).startswith('/tmp/simple_streaming_relation_c_memory_r16_k4_seed43_20261130/')
                    shutil.rmtree(cache)
        if fail:put(CTL/('FAILED_'+SLOT+'.json'),fail);raise SystemExit(1)
        pending=[(d,l)for l in range(1,65)for d in ['Logic','Factuality']if not done(d,l)]
        if not pending and not active:break
        used,limit=mem();free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
        # Initial admission uses conservative peaks; observed per-layer peaks replace them.
        peaks={}
        for d in ['Logic','Factuality']:
            stats=[]
            for f in (ROOT/d/'SimpleStreaming').glob('layer_*/RESOURCE_PROFILE.json'):
                try:stats.append(json.loads(f.read_text()))
                except (OSError,ValueError):pass
            peaks[d]=(max([x['gpu_peak_bytes']for x in stats],default=(6.0 if d=='Logic'else 3.5)*2**30)/2**20+450,max([x['host_peak_bytes']for x in stats],default=4.0*2**30))
        reserved=sum(peaks[d][0]for d,l in active);RAM_reserved=sum(peaks[d][1]for d,l in active)
        if used<.76*limit and len(active)<max(1,int(cpu_quota())) and shutil.disk_usage('/tmp').free>8*2**30:
            for d,l in pending:
                if(d,l)in active:continue
                gpu,ram=peaks[d]
                if free<gpu+900 or reserved+gpu>.88*total or used+ram>.84*limit or RAM_reserved+ram>.84*limit:continue
                folder=ROOT/d/'SimpleStreaming'/f'layer_{l:02d}';folder.mkdir(parents=True,exist_ok=True)
                lock=lockfile(folder/'.dispatch.lock')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close();continue
                if done(d,l):lock.close();continue
                log=(LOG/f'{d}.L{l:02d}.slot{SLOT}.log').open('a')
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),'fit',d,str(l)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[(d,l)]=(p,lock,log);break
        put(CTL/('LIVE_'+SLOT+'.json'),dict(time=time.time(),elapsed=time.time()-start,active=[dict(domain=d,layer=l,pid=x[0].pid)for(d,l),x in active.items()],completed={d:sum(done(d,l)for l in range(1,65))for d in ['Logic','Factuality']},RAM_used=used,RAM_limit=limit,GPU_free_MiB=free,admission_peaks=peaks))
        time.sleep(1)
    if SLOT=='0':
        for d in ['Logic','Factuality']:
            subprocess.run([sys.executable,'-u',str(HERE/'worker.py'),'finalize',d],env=env,check=True)
    put(CTL/('COMPLETE_'+SLOT+'.json'),dict(time=time.time()))
