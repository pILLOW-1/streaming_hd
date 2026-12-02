"""Disjoint domain/layer units, common preparation, independent two-arm fits and states."""
import os,sys,time,json,subprocess,fcntl,shutil,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;SLOT=sys.argv[1]
ARMS=('UniformTokens','UniformSteps');DOMAINS=('Logic','Factuality')
LOG=ROOT/'logs';CTL=ROOT/'control';CLAIMS=CTL/'layer_claims'
for p in [LOG,CTL,CLAIMS]:p.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def mem():
    p=Path('/sys/fs/cgroup')
    if (p/'memory.current').exists():
        d=dict(l.split() for l in (p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.current').read_text())-max(0,int(d.get('file',0))-int(d.get('shmem',0)))),int((p/'memory.max').read_text())
    p=p/'memory';d=dict(l.split() for l in (p/'memory.stat').read_text().splitlines());return max(0,int((p/'memory.usage_in_bytes').read_text())-max(0,int(d.get('total_cache',d.get('cache',0)))-int(d.get('total_shmem',d.get('shmem',0))))),int((p/'memory.limit_in_bytes').read_text())
def cpu_quota():
    p=Path('/sys/fs/cgroup/cpu.max')
    if p.exists():
        q,period=p.read_text().split();return len(os.sched_getaffinity(0)) if q=='max' else float(q)/float(period)
    p=Path('/sys/fs/cgroup/cpu');q=int((p/'cpu.cfs_quota_us').read_text());period=int((p/'cpu.cfs_period_us').read_text());return len(os.sched_getaffinity(0)) if q<0 else q/period
def cpu_usage():
    p=Path('/sys/fs/cgroup/cpu.stat')
    if p.exists():return int(dict(l.split() for l in p.read_text().splitlines())['usage_usec'])/1e6
    return int(Path('/sys/fs/cgroup/cpuacct/cpuacct.usage').read_text())/1e9
def put(p,v):
    q=p.with_suffix('.'+SLOT+'.pending');q.write_text(json.dumps(v));q.replace(p)
def done(d,l):return all((ROOT/d/a/f'layer_{l:02d}'/'DONE.json').exists() for a in ARMS)
def existing_units():
    found={}
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=f.read_bytes().split(b'\0');target=str(HERE/'worker.py').encode()
            if target not in args:continue
            j=args.index(target)
            if args[j+1]!=b'fit_pair':continue
            found[(args[j+2].decode(),int(args[j+3]))]=int(f.parent.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError,IndexError,ValueError):continue
    return found
gate=json.loads((ROOT/'reports/MODEL_GATE.json').read_text());assert gate['status']=='PASS' and gate['worker_SHA256']==hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()
pooling_gate=json.loads((ROOT/'reports/POOLING_GATE.json').read_text());assert pooling_gate['status']=='PASS' and pooling_gate['worker_SHA256']==gate['worker_SHA256']
with (CTL/('controller_'+SLOT+'.lock')).open('a') as owner:
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);active={};start=time.time();fail=[];admission=min(2,max(1,math.ceil(cpu_quota())));last_admission=start;previous_cpu=cpu_usage();previous_clock=time.monotonic();CPU_fraction=0.
    while True:
        for key,(p,lock,log) in list(active.items()):
            if p.poll() is None:continue
            log.close();lock.close();del active[key]
            if not done(*key):fail.append(dict(domain=key[0],layer=key[1],exit=p.returncode))
            else:
                cache=Path('/tmp/previous_state_uniform_prefix_seed43_20261202')/key[0]/f'layer_{key[1]:02d}'
                if cache.exists():
                    assert str(cache.resolve()).startswith('/tmp/previous_state_uniform_prefix_seed43_20261202/');shutil.rmtree(cache)
        if fail:put(CTL/('FAILED_'+SLOT+'.json'),fail);raise SystemExit(1)
        pending=[(d,l) for l in range(1,65) for d in DOMAINS if not done(d,l)]
        live=existing_units()
        if not pending and not active and not live:break
        used,limit=mem();free,total=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
        peaks={}
        for d in DOMAINS:
            stats=[]
            for a in ARMS:
                for f in (ROOT/d/a).glob('layer_*/RESOURCE_PROFILE.json'):
                    try:stats.append(json.loads(f.read_text()))
                    except (OSError,ValueError):pass
            peaks[d]=(max([x['gpu_peak_bytes'] for x in stats],default=(3.5 if d=='Logic' else 1.8)*2**30)/2**20+450,max([x['host_peak_bytes'] for x in stats],default=5.0*2**30))
        reserved=sum(peaks[d][0] for d,l in live);RAM_reserved=sum(peaks[d][1] for d,l in live)
        disk_reserved=sum((3.5 if d=='Logic' else 1.5)*2**30 for d,l in live)
        now=time.monotonic();consumed=cpu_usage();CPU_fraction=max(0.,(consumed-previous_cpu)/max(.001,now-previous_clock)/cpu_quota());previous_cpu=consumed;previous_clock=now
        measured=any(any((ROOT/d/a).glob('layer_*/RESOURCE_PROFILE.json')) for d in DOMAINS for a in ARMS)
        if measured and CPU_fraction<.70 and time.time()-last_admission>=15:
            admission=min(128,admission+1);last_admission=time.time()
        admission=min(admission,int(os.environ.get('MAX_LAYER_WORKERS','128')))
        if used<.80*limit and len(live)<admission:
            for d,l in pending:
                if (d,l) in live or (d,l) in active:continue
                gpu,ram=peaks[d];disk_need=(3.5 if d=='Logic' else 1.5)*2**30
                if free<gpu+900 or reserved+gpu>.88*total or used+ram>.84*limit or RAM_reserved+ram>.84*limit or shutil.disk_usage('/tmp').free<8*2**30+disk_need or disk_reserved+disk_need>32_000_000_000:continue
                lock=(CLAIMS/f'{d}.L{l:02d}.lock').open('a')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close();continue
                if done(d,l):lock.close();continue
                log=(LOG/f'{d}.L{l:02d}.slot{SLOT}.log').open('a')
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),'fit_pair',d,str(l)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
                active[(d,l)]=(p,lock,log);break
        put(CTL/('LIVE_'+SLOT+'.json'),dict(time=time.time(),elapsed=time.time()-start,active=[dict(domain=d,layer=l,pid=pid) for (d,l),pid in live.items()],completed={d:{a:len(list((ROOT/d/a).glob('layer_*/DONE.json'))) for a in ARMS} for d in DOMAINS},RAM_used=used,RAM_limit=limit,GPU_free_MiB=free,admission_peaks=peaks,CPU_quota=cpu_quota(),CPU_fraction=CPU_fraction,admission_limit=admission))
        time.sleep(2)
    if SLOT=='0':
        for d in DOMAINS:
            for a in ARMS:subprocess.run([sys.executable,'-u',str(HERE/'worker.py'),'finalize',d,a],env=env,check=True)
    put(CTL/('COMPLETE_'+SLOT+'.json'),dict(time=time.time()))
