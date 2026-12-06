import os,sys,time,json,subprocess,fcntl,threading,traceback
from pathlib import Path
from worker_io4 import ROOT,HERE,ARM,rd,write,stopped
slot=int(sys.argv[1]);live=[]
def inactive_file():
    for p in [Path('/sys/fs/cgroup/memory.stat'),Path('/sys/fs/cgroup/memory/memory.stat')]:
        if not p.exists():continue
        d={line.split()[0]:int(line.split()[1]) for line in p.read_text().splitlines()}
        value=lambda name:d.get('total_'+name,d.get(name,0))
        clean=value('active_file')+value('inactive_file')-value('mapped_file')-value('dirty')-value('writeback')-value('file_dirty')-value('file_writeback')
        return max(0,clean)
    return 0
class AdoptedProcess:
    def __init__(self,pid):self.pid=pid;self.returncode=None
    def poll(self):
        p=Path('/proc')/str(self.pid)/'stat'
        if not p.exists() or p.read_text().split()[2]=='Z':self.returncode=0;return 0
        return None
    def wait(self,timeout):
        start=time.time()
        while self.poll() is None:
            if time.time()-start>=timeout:raise subprocess.TimeoutExpired('adopted',timeout)
            time.sleep(.5)
    def terminate(self):
        if self.poll() is None:os.kill(self.pid,15)
adopt=ROOT/'control'/('ADOPT_'+str(slot)+'.json')
if adopt.exists():
    for row in rd(adopt)['fits']:
        p=AdoptedProcess(row['pid'])
        if p.poll() is None:live.append(dict(process=p,row={'domain':row['domain'],'layer':row['layer']}))

def memfree():
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    limit=Path('/sys/fs/cgroup/memory.max');usage=Path('/sys/fs/cgroup/memory.current')
    if limit.exists() and limit.read_text().strip()!='max':available=min(available,int(limit.read_text())-int(usage.read_text())+inactive_file())
    v1=Path('/sys/fs/cgroup/memory/memory.limit_in_bytes');u1=Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
    if v1.exists():available=min(available,int(v1.read_text())-int(u1.read_text())+inactive_file())
    return available
def claim():
    with (ROOT/'control/queue.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        tasks=rd(ROOT/'control/tasks.json')
        for row in tasks:
            leaf=ROOT/row['domain']/ARM/f"layer_{row['layer']:02d}"
            if (leaf/'DONE.json').exists():continue
            tag=ROOT/'control'/f"claim_{row['domain']}_{row['layer']:02d}.json"
            if tag.exists():continue
            need=(33 if row['domain']=='Science' else 8)*(1<<30)
            if memfree()<need+(4<<30):continue
            write(tag,dict(slot=slot,pid=os.getpid(),time=time.time(),**row));return row
    return None
def pump(pipe,path):
    # Finite application-log budget per fit; drain stdout even after budget is exhausted.
    with path.open('ab') as f:
        remaining=max(0,(8<<20)-f.tell())
        for chunk in iter(lambda:pipe.read(65536),b''):
            if remaining:f.write(chunk[:remaining]);f.flush();remaining=max(0,remaining-len(chunk))
def launch(row):
    log=ROOT/'logs'/f"{row['domain']}.L{row['layer']:02d}.log"
    p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker_io4.py'),'fit',row['domain'],str(row['layer'])],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    threading.Thread(target=pump,args=(p.stdout,log),daemon=True).start();return dict(process=p,row=row)
while not stopped():
    for entry in list(live):
        if entry['process'].poll() is not None:
            row=entry['row'];write(ROOT/'control'/f"EXIT_{row['domain']}_{row['layer']:02d}.json",dict(**row,slot=slot,exit=entry['process'].returncode,time=time.time()));live.remove(entry)
    # Start one fit, then admit additional independent fits only after actual peak profiles exist.
    ready=not live
    if live:
        profiles=[ROOT/e['row']['domain']/ARM/f"layer_{e['row']['layer']:02d}"/'FIRST_UPDATE.json' for e in live]
        if all(p.exists() for p in profiles):
            stats=[rd(p) for p in profiles];peak=max(x['gpu_peak'] for x in stats)
            used,total=[int(z) for z in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')]
            cpu=Path('/sys/fs/cgroup/cpu.max');quota=cpu.read_text().split() if cpu.exists() else ['max','100000'];cores=os.cpu_count() if quota[0]=='max' else int(quota[0])/int(quota[1])
            v1=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');period=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
            if v1.exists() and int(v1.read_text())>0:cores=int(v1.read_text())/int(period.read_text())
            ready=len(live)<max(1,int(cores)) and used*(1<<20)+peak*1.4<total*(1<<20)*.85
    if ready:
        row=claim()
        if row:live.append(launch(row))
    write(ROOT/'control'/f'LIVE_{slot}.json',dict(slot=slot,time=time.time(),free_host=memfree(),fits=[dict(pid=e['process'].pid,**e['row']) for e in live]))
    if not live and not any(not (ROOT/r['domain']/ARM/f"layer_{r['layer']:02d}"/'DONE.json').exists() for r in rd(ROOT/'control/tasks.json')):break
    time.sleep(5)
# Let each fit finish its current update and atomically save its complete mid-epoch state.
for e in live:
    try:e['process'].wait(timeout=max(1,rd(ROOT/'BUDGET.json')['deadline']-time.time()-5))
    except subprocess.TimeoutExpired:e['process'].terminate()
write(ROOT/'control'/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time(),slot=slot,deadline=rd(ROOT/'BUDGET.json')['deadline']))
