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
def done(d,l):return(ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}'/'DONE.json').exists()
def entry(folder,host=False):
    pin=folder/'WORKER_ENTRY.json'
    if pin.exists():return json.loads(pin.read_text())['entry']
    name='worker.py'if(folder/'resume.pt').exists()else('worker_host.py'if host else'worker_v2.py')
    put(pin,dict(entry=name));return name
def dispatch_lock(path):
    # Cross-host create races can return EEXIST even for append-open.
    # Create exclusively or open the existing inode without O_CREAT.
    for attempt in range(8):
        try:
            try:fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_EXCL,0o600)
            except FileExistsError:fd=os.open(path,os.O_RDWR)
            return os.fdopen(fd,'r+')
        except OSError as e:
            if e.errno not in [2,17]:raise
            time.sleep(.025*(attempt+1))
    raise RuntimeError('Dispatch lock visibility did not settle: '+str(path))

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
            if not proc.exists()or not any(str(HERE/name).encode()in proc.read_bytes().split(bytes([0]))for name in ['worker.py','worker_v2.py','worker_host.py','worker_cont.py']):continue
            folder=ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}'
            lock=dispatch_lock(folder/'.dispatch.lock');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            log=(LOG/f'adopted.{pid}.log').open('a');active[(d,l)]=(Adopted(pid),lock,log)
            pass # Existing fits were never stopped or signalled
        recovery.rename(recovery.with_suffix('.adopted.json'))
    put(CTL/('RECOVERY_READY_'+SLOT+'.json'),dict(active=[dict(domain=d,layer=l,pid=x[0].pid)for(d,l),x in active.items()],controller_PID=os.getpid(),time=time.time()))
    while True:
        for key,(p,lock,log)in list(active.items()):
            if p.poll() is None:continue
            log.close();lock.close();del active[key]
            if not done(*key):fail.append(dict(domain=key[0],layer=key[1],exit=p.returncode))
            else:
                # Only this run's derived temporary CPU buffers; immutable source shards stay on the volume.
                cache=Path('/tmp/hami_step_previous_state_seed43_20261202')/key[0]/f'layer_{key[1]:02d}'
                if cache.exists():
                    assert str(cache.resolve()).startswith('/tmp/hami_step_previous_state_seed43_20261202/')
                    shutil.rmtree(cache)
        if fail:put(CTL/('FAILED_'+SLOT+'.json'),fail);raise SystemExit(1)
        pending=[(d,l)for l in range(1,65)for d in ['Logic','Factuality']if not done(d,l)]
        if not pending and not active:break
        used,limit=mem();free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
        # Initial admission uses conservative peaks; observed per-layer peaks replace them.
        peaks={};measured={};disk_peaks={};host_peaks={};host_measured={}
        for d in ['Logic','Factuality']:
            stats=[];host_stats=[]
            for f in (ROOT/d).glob('*/layer_*/RESOURCE_PROFILE.json'):
                try:
                    v=json.loads(f.read_text())
                    if v.get('runtime_worker_SHA256')==__import__('hashlib').sha256((HERE/'worker_host.py').read_bytes()).hexdigest():host_stats.append(v)
                    else:stats.append(v)
                except (OSError,ValueError):pass
            disk_peaks[d]=max([x.get('cache_peak_bytes',0)for x in stats],default=(2.0 if d=='Logic'else 1.0)*2**30);measured[d]=bool(stats);peaks[d]=(max([x['gpu_peak_bytes']for x in stats],default=(9.0 if d=='Logic'else 5.0)*2**30)/2**20+450,max([x['host_peak_bytes']for x in stats],default=(12.0 if d=='Logic'else 6.5)*2**30))
            host_measured[d]=bool(host_stats)
            host_peaks[d]=(max([x['gpu_peak_bytes']for x in host_stats],default=2.5*2**30)/2**20+450,max([x['host_peak_bytes']for x in host_stats],default=14.0*2**30))
        def placement(d,l):
            pin=ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}'/'WORKER_ENTRY.json'
            return host_peaks[d]if pin.exists()and json.loads(pin.read_text())['entry']=='worker_host.py'else peaks[d]
        reserved=sum(placement(d,l)[0]for d,l in active);RAM_reserved=sum(placement(d,l)[1]for d,l in active)
        if not(CTL/'GLOBAL_RECOVERY_HOLD').exists()and used<.76*limit and shutil.disk_usage('/tmp').free>8*2**30:
            for d,l in pending:
                if(d,l)in active:continue
                cg=Path('/sys/fs/cgroup');quota_path=cg/'cpu.max'
                if quota_path.exists():
                    q,p=quota_path.read_text().split();cpu_slots=int(os.cpu_count())if q=='max'else max(1,int(q)//int(p))
                else:
                    q=int((cg/'cpu/cpu.cfs_quota_us').read_text());p=int((cg/'cpu/cpu.cfs_period_us').read_text());cpu_slots=int(os.cpu_count())if q<0 else max(1,q//p)
                if len(active)>=cpu_slots:continue
                if sum(disk_peaks[a]for a,b in active)+disk_peaks[d]>shutil.disk_usage('/tmp').total-8*2**30:continue
                def admits(pair):
                    gpu,ram=pair
                    return free>=gpu+900 and reserved+gpu<=.88*total and used+ram<=.84*limit and RAM_reserved+ram<=.84*limit
                host=False
                if not measured[d] and active:continue
                if not admits(peaks[d]):
                    prior=ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}'
                    if(prior/'resume.pt').exists()or(prior/'WORKER_ENTRY.json').exists():continue
                    if not host_measured[d]and SLOT!='0':continue
                    if not admits(host_peaks[d]):continue
                    host=True
                gpu,ram=host_peaks[d]if host else peaks[d]
                folder=ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}';folder.mkdir(parents=True,exist_ok=True)
                lock=dispatch_lock(folder/'.dispatch.lock')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close();continue
                if done(d,l):lock.close();continue
                log=(LOG/f'{d}.L{l:02d}.slot{SLOT}.log').open('a')
                p=subprocess.Popen([sys.executable,'-u',str(HERE/entry(folder,host)),'fit',d,str(l)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[(d,l)]=(p,lock,log);break
        put(CTL/('LIVE_'+SLOT+'.json'),dict(time=time.time(),elapsed=time.time()-start,active=[dict(domain=d,layer=l,pid=x[0].pid)for(d,l),x in active.items()],completed={d:sum(done(d,l)for l in range(1,65))for d in ['Logic','Factuality']},RAM_used=used,RAM_limit=limit,GPU_free_MiB=free,admission_peaks=peaks,host_bank_admission_peaks=host_peaks))
        time.sleep(1)
    if SLOT=='0':
        for d in ['Logic','Factuality']:
            for arm in ['HaMIStepPreviousState']:
                from importlib.util import spec_from_file_location,module_from_spec
                # Read numeric VAL ranking; never evaluate a candidate here.
                rows=[json.loads((ROOT/d/arm/f'layer_{l:02d}'/'DONE.json').read_text())for l in range(1,65)]
                winner=max(rows,key=lambda r:(r['metrics']['mean_AUROC'],r['metrics']['mean_AP'],-r['metrics']['mean_BCE']))
                selected=entry(ROOT/d/arm/f"layer_{winner['layer']:02d}")
                subprocess.run([sys.executable,'-u',str(HERE/selected),'finalize',d,arm],env=env,check=True)
    put(CTL/('COMPLETE_'+SLOT+'.json'),dict(time=time.time()))
