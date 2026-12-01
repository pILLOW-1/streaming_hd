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
def put(p,v):
    q=p.with_suffix('.'+SLOT+'.pending');q.write_text(json.dumps(v));q.replace(p)
def done(d,l):return(ROOT/d/'PAIR'/f'layer_{l:02d}'/'DONE.json').exists()
def entry(folder):
    p=folder/'RUNTIME_ENTRY.json'
    if p.exists():return json.loads(p.read_text())['entry']
    value='worker.py'if any((folder.parent.parent/arm/folder.name/'resume.pt').exists()for arm in ['SharedAdapterFixedQueries','SharedAdapterDualQueries'])else'worker_v2.py'
    put(p,{'entry':value});return value
class Adopted:
    def __init__(self,pid):self.pid=pid;self.returncode=None
    def poll(self):
        p=Path('/proc')/str(self.pid)/'stat'
        if not p.exists()or p.read_text().split()[2]=='Z':self.returncode=0;return 0
        return None

with (CTL/('controller_'+SLOT+'.lock')).open('a')as owner:
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);active={};start=time.time();fail=[]
    recovery=CTL/('RECOVER_'+SLOT+'.json')
    if recovery.exists():
        for row in json.loads(recovery.read_text()):
            d,l,pid=row['domain'],row['layer'],row['pid']
            proc=Path('/proc')/str(pid)/'cmdline'
            if not proc.exists()or not any(str(HERE/name).encode()in proc.read_bytes().split(bytes([0]))for name in ['worker.py','worker_v2.py']):continue
            folder=ROOT/d/'PAIR'/f'layer_{l:02d}'
            lock=(folder/'.dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            log=(LOG/f'adopted.{pid}.log').open('a');active[(d,l)]=(Adopted(pid),lock,log)
            os.kill(pid,__import__('signal').SIGCONT)
        recovery.rename(recovery.with_suffix('.adopted.json'))
    while True:
        for key,(p,lock,log)in list(active.items()):
            if p.poll() is None:continue
            log.close();lock.close();del active[key]
            if not done(*key):fail.append(dict(domain=key[0],layer=key[1],exit=p.returncode))
            else:
                # Only this run's derived temporary CPU buffers; immutable source shards stay on the volume.
                cache=Path('/tmp/shared_adapter_dual_query_seed43_20261201')/key[0]/f'layer_{key[1]:02d}'
                if cache.exists():
                    assert str(cache.resolve()).startswith('/tmp/shared_adapter_dual_query_seed43_20261201/')
                    shutil.rmtree(cache)
        if fail:put(CTL/('FAILED_'+SLOT+'.json'),fail);raise SystemExit(1)
        pending=[(d,l)for l in range(1,65)for d in ['Logic','Factuality']if not done(d,l)]
        if not pending and not active:break
        used,limit=mem();free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
        # Initial admission uses conservative peaks; observed per-layer peaks replace them.
        peaks={};measured={}
        for d in ['Logic','Factuality']:
            stats=[]
            for f in (ROOT/d).glob('*/layer_*/RESOURCE_PROFILE.json'):
                try:stats.append(json.loads(f.read_text()))
                except (OSError,ValueError):pass
            measured[d]=bool(stats);peaks[d]=(max([x['gpu_peak_bytes']for x in stats],default=(8.0 if d=='Logic'else 4.5)*2**30)/2**20+450,max([x['host_peak_bytes']for x in stats],default=(12.0 if d=='Logic'else 6.5)*2**30))
        reserved=sum(peaks[d][0]for d,l in active);RAM_reserved=sum(peaks[d][1]for d,l in active)
        if used<.76*limit and shutil.disk_usage('/tmp').free>8*2**30:
            for d,l in pending:
                if(d,l)in active:continue
                gpu,ram=peaks[d]
                if not measured[d] and active:continue
                if free<gpu+900 or reserved+gpu>.88*total or used+ram>.84*limit or RAM_reserved+ram>.84*limit:continue
                folder=ROOT/d/'PAIR'/f'layer_{l:02d}';folder.mkdir(parents=True,exist_ok=True)
                lock=(folder/'.dispatch.lock').open('a')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close();continue
                if done(d,l):lock.close();continue
                log=(LOG/f'{d}.L{l:02d}.slot{SLOT}.log').open('a')
                p=subprocess.Popen([sys.executable,'-u',str(HERE/entry(folder)),'fit',d,str(l)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[(d,l)]=(p,lock,log);break
        put(CTL/('LIVE_'+SLOT+'.json'),dict(time=time.time(),elapsed=time.time()-start,active=[dict(domain=d,layer=l,pid=x[0].pid)for(d,l),x in active.items()],completed={d:sum(done(d,l)for l in range(1,65))for d in ['Logic','Factuality']},RAM_used=used,RAM_limit=limit,GPU_free_MiB=free,admission_peaks=peaks))
        time.sleep(1)
    if SLOT=='0':
        for d in ['Logic','Factuality']:
            for arm in ['SharedAdapterFixedQueries','SharedAdapterDualQueries']:
                subprocess.run([sys.executable,'-u',str(HERE/'worker_v2.py'),'finalize',d,arm],env=env,check=True)
    put(CTL/('COMPLETE_'+SLOT+'.json'),dict(time=time.time()))
