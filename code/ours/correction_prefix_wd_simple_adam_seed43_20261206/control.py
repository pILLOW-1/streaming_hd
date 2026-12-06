"""Local task-scoped RunPod control. No account credential enters any pod."""
from pathlib import Path
import sys,json,time,subprocess,os,tarfile,io,base64
LOCAL=Path(__file__).resolve().parent;WORKSPACE=next(p for p in LOCAL.parents if (p/'MEMORY.md').exists())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'));import runpod_local_cli as api
STATE=WORKSPACE/'experiments/simple_streaming_framework_exploration/readout/correction_prefix_wd_simple_adam_seed43_20261206/runtime'
REMOTE='/workspace/streaming_hd/ours/correction_prefix_wd_simple_adam_seed43_20261206'
RUN='/workspace/qwen_relation/results/correction_prefix_wd_simple_adam_seed43_20261206'
def write(p,v):p.write_text(json.dumps(v,indent=2))
def pod(slot):return json.loads((STATE/f'POD_{slot}.json').read_text())['id']
def command(slot,code,timeout=25):
    if len(code)>3900:
        path='/tmp/fixedtraj_control_'+str(slot)+'_'+str(time.time_ns())+'.py'
        blob=base64.b64encode(code.encode()).decode()
        command(slot,"from pathlib import Path;Path("+repr(path)+").write_bytes(b'')")
        for first in range(0,len(blob),2600):
            command(slot,"import base64;from pathlib import Path;p=Path("+repr(path)+");p.open('ab').write(base64.b64decode("+repr(blob[first:first+2600])+"))")
        code="from pathlib import Path;p=Path("+repr(path)+");exec(compile(p.read_text(),str(p),'exec'))"
    out=api.rest('POST','/v2/pods/'+pod(slot)+'/exec',{'command':['python3','-c',code],'timeoutSeconds':min(timeout,25)},timeout=timeout+20)
    if out.get('exitCode')!=0:raise RuntimeError(str(out)[-3500:])
    return out.get('stdout','')
def close(slot):
    name=f'qwen-prefixwd-20261206-{slot}';ident=pod(slot)
    rows=api.safe_pods(api.call(['pod','list','--all']));matches=[r for r in rows if r['id']==ident]
    if matches:
        assert matches[0]['name']==name
        try:
            # CPU instances are terminated directly; all data is on the retained network volume.
            api.call(['pod','delete',ident])
        except Exception:
            remaining=api.safe_pods(api.call(['pod','list','--all']))
            if any(r['id']==ident for r in remaining):raise
    write(STATE/f'CLOSED_{slot}.json',dict(id=ident,time=time.time(),network_volume_retained=True))
def guard():
    import msvcrt
    lock=(STATE/'guard.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    budget=json.loads((STATE/'BUDGET.json').read_text())
    while time.time()<budget['deadline']-10:
        if budget['deadline']-time.time()<100:
            time.sleep(min(1,max(.1,budget['deadline']-10-time.time())));continue
        for slot in range(4):
            if (STATE/f'POD_{slot}.json').exists() and not (STATE/f'CLOSED_{slot}.json').exists():
                try:
                    if 'id' not in json.loads((STATE/f'POD_{slot}.json').read_text()):continue
                    progress=json.loads(command(slot,f"import json;from pathlib import Path;p=Path({RUN!r});print(json.dumps(dict(complete=(p/'reports/ALL_ACCEPTED_AND_RETURNED.json').exists(),done=len(list(p.glob('*/layer_*/DONE.json'))))))"))
                    if progress['complete']:close(slot)
                except Exception as e:write(STATE/f'GUARD_STATUS_{slot}.json',dict(time=time.time(),error=str(e)[:600]))
        time.sleep(10)
    from concurrent.futures import ThreadPoolExecutor
    owned=[slot for slot in range(4) if (STATE/f'POD_{slot}.json').exists() and 'id' in json.loads((STATE/f'POD_{slot}.json').read_text()) and not (STATE/f'CLOSED_{slot}.json').exists()]
    def stop_owned(slot):
        data=json.loads((STATE/f'POD_{slot}.json').read_text());assert data['name']==f'qwen-prefixwd-20261206-{slot}'
        api.call(['pod','delete',data['id']],timeout=15)
        write(STATE/f'STOPPED_{slot}.json',dict(id=data['id'],time=time.time()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(stop_owned,owned))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(close,owned))
    rows=api.safe_pods(api.call(['pod','list','--all']));ids={json.loads(p.read_text()).get('id') for p in STATE.glob('POD_*.json')}
    write(STATE/'DEADLINE_CLOSEOUT.json',dict(time=time.time(),remaining=[r['id'] for r in rows if r['id'] in ids],partial_state_retained_on_existing_volume=True))
def create(slot):
    if not (STATE/'BUDGET.json').exists():
        start=time.time();write(STATE/'BUDGET.json',dict(started=start,deadline=start+3600,max_cards=1,max_hourly_USD=.28,volume='okw90e3tfg',hard_stop=True))
        log=(STATE/'budget_guard.log').open('ab');p=subprocess.Popen([sys.executable,str(LOCAL/'control.py'),'guard'],cwd=WORKSPACE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);write(STATE/'GUARD_PROCESS.json',dict(pid=p.pid,started=start))
    name=f'qwen-prefixwd-20261206-{slot}';receipt=STATE/f'POD_{slot}.json';rows=api.safe_pods(api.call(['pod','list','--all']))
    matches=[r for r in rows if r.get('name')==name]
    if matches:
        assert len(matches)==1;write(receipt,matches[0]);print(json.dumps(matches[0]));return
    assert not receipt.exists(),'Uncertain prior create: inspect before retry'
    assert time.time()<json.loads((STATE/'BUDGET.json').read_text())['deadline']-300
    write(receipt,dict(status='SUBMITTING',name=name));pub=(WORKSPACE/'tmp/autodl_control/runpod_a100_ssh/id_ed25519.pub').read_text().strip()
    try:
        p=api.call(['pod','create','--name',name,'--image','runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404','--gpu-id',os.environ.get('CURVE_PROBE_GPU','NVIDIA RTX 2000 Ada Generation'),'--gpu-count','1','--cloud-type','SECURE','--data-center-ids','EU-RO-1','--network-volume-id','okw90e3tfg','--volume-mount-path','/workspace','--container-disk-in-gb','40','--ports','22/tcp','--env',json.dumps({'PUBLIC_KEY':pub})],timeout=85)
        safe={k:p.get(k) for k in ['id','name','desiredStatus','costPerHr','memoryInGb','vcpuCount']};write(receipt,safe)
        if safe['costPerHr'] is None or safe['costPerHr']>.281:close(slot);raise RuntimeError('GPU exceeds .28/hour; closed')
        print(json.dumps(safe))
    except Exception as e:write(STATE/f'CREATE_ERROR_{slot}.json',dict(error=str(e)[:1000],time=time.time()));raise

def create_cpu(slot):
    import urllib.request,urllib.error
    name=f'qwen-prefixwd-20261206-{slot}';receipt=STATE/f'POD_{slot}.json'
    assert not receipt.exists(),'Inspect previous or uncertain attempt first'
    assert time.time()<json.loads((STATE/'BUDGET.json').read_text())['deadline']-300
    rows=api.safe_pods(api.call(['pod','list','--all']));assert not any(r['name']==name for r in rows)
    cat=json.loads((STATE/'CPU_CATALOG.json').read_text());flavor=os.environ.get('PREFIX_WD_CPU','cpu5m');entry=next(r for r in cat['cpus']if r['id']==flavor);assert entry['ramGbPerVcpu']*4==32 and entry['price']['securePerVcpu']*4<=.28
    write(receipt,dict(status='SUBMITTING',name=name,compute='CPU',hourly_cap=.28))
    key,_=api.credential()
    body=dict(name=name,image='runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404',cloud='SECURE',cpu=dict(id=flavor,vcpuCount=4),disk=40,mounts={'network':[{'volumeId':'okw90e3tfg','path':'/workspace'}]},dataCenterIds=['EU-RO-1'],cmd=['bash','-lc','sleep 4000'])
    req=urllib.request.Request('https://api.runpod.io/v2/pods',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=60)as response:value=json.load(response)
        p=value.get('pod',value);assert p.get('id');safe={k:p.get(k)for k in ['id','name','desiredStatus','costPerHr','memoryInGb','vcpuCount','computeType']};write(receipt,safe)
        if safe.get('costPerHr')is None:
            actual=api.call(['pod','get',safe['id']]);safe.update({k:actual.get(k)for k in ['costPerHr','memoryInGb','vcpuCount','computeType']});write(receipt,safe)
        if safe['costPerHr']is None or safe['costPerHr']>.28:close(slot);raise RuntimeError('CPU exceeds original hourly cap; closed')
        print(json.dumps(safe))
    except urllib.error.HTTPError as e:raise RuntimeError('CPU create HTTP '+str(e.code)+': '+e.read().decode(errors='replace').replace(key,'[REDACTED]')[:1200])

def stage(slot):
    blob=''
    if slot==0:
        b=io.BytesIO()
        with tarfile.open(fileobj=b,mode='w:gz') as t:
            for f in LOCAL.iterdir():
                if f.suffix in ['.py','.json'] and f.name!='control.py':t.add(f,arcname=f.name)
        blob=base64.b64encode(b.getvalue()).decode()
    code=f'''import os,json,subprocess,base64,io,tarfile
from pathlib import Path
s=Path({REMOTE!r});r=Path({RUN!r});slot={slot}
if slot==0:
 assert not s.exists() and not r.exists(),'Never overwrite existing experiment'
 s.mkdir(parents=True);r.mkdir(parents=True)
 for name in ['control','reports','logs']:(r/name).mkdir()
 with tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})),mode='r:gz') as t:
  assert all(m.isfile() and '/' not in m.name and '..' not in m.name for m in t.getmembers());t.extractall(s)
 import hashlib
 source=Path('/workspace/streaming_hd/ours/correction_readout_raw_probe_seed43_20261206/SPLIT.json');raw=source.read_bytes();assert hashlib.sha256(raw).hexdigest()=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124'
 plan=json.loads(raw)
 for d in plan['domains'].values():d['records']=[row for row in d['records'] if row['split'] in ['train','val']]
 (s/'SPLIT.json').write_text(json.dumps(plan));assert all(row['split']!='test' for d in plan['domains'].values() for row in d['records'])
 (r/'BUDGET.json').write_text({(STATE/'BUDGET.json').read_text()!r})
 (r/'control/tasks.json').write_text((s/'config.json').read_text())
else:assert (s/'SPLIT.json').exists()
cmd="python3 -m venv --system-site-packages /opt/causal_venv && /opt/causal_venv/bin/pip install scikit-learn==1.7.2 && /opt/causal_venv/bin/python -u "+str(s/'worker.py')+" gate && /opt/causal_venv/bin/python -u "+str(s/'controller.py')+" "+str(slot)
p=subprocess.Popen(['bash','-lc',cmd],stdout=(r/'logs'/('controller_'+str(slot)+'.log')).open('ab'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}})
print(json.dumps(dict(slot=slot,pid=p.pid,compute='CPU',host_cpus=os.cpu_count())))
'''
    print(command(slot,code));write(STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=pod(slot)))
if __name__=='__main__':
    action=sys.argv[1]
    if action=='guard':guard()
    else:globals()[action](int(sys.argv[2]))
