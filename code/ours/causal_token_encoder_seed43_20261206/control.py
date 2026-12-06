"""Local task-scoped RunPod control. No account credential enters any pod."""
from pathlib import Path
import sys,json,time,subprocess,os,tarfile,io,base64
LOCAL=Path(__file__).resolve().parent;WORKSPACE=next(p for p in LOCAL.parents if (p/'MEMORY.md').exists())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'));import runpod_local_cli as api
STATE=WORKSPACE/'experiments/simple_streaming_framework_exploration/readout/causal_token_encoder_seed43_20261206/runtime'
REMOTE='/workspace/streaming_hd/ours/causal_token_encoder_seed43_20261206'
RUN='/workspace/qwen_relation/results/causal_token_encoder_seed43_20261206'
def write(p,v):p.write_text(json.dumps(v,indent=2))
def pod(slot):return json.loads((STATE/f'POD_{slot}.json').read_text())['id']
def command(slot,code,timeout=25):
    if len(code)>3900:
        path='/tmp/causal64_control_'+str(slot)+'_'+str(time.time_ns())+'.py'
        blob=base64.b64encode(code.encode()).decode()
        command(slot,"from pathlib import Path;Path("+repr(path)+").write_bytes(b'')")
        for first in range(0,len(blob),2600):
            command(slot,"import base64;from pathlib import Path;p=Path("+repr(path)+");p.open('ab').write(base64.b64decode("+repr(blob[first:first+2600])+"))")
        code="from pathlib import Path;p=Path("+repr(path)+");exec(compile(p.read_text(),str(p),'exec'))"
    out=api.rest('POST','/v2/pods/'+pod(slot)+'/exec',{'command':['python3','-c',code],'timeoutSeconds':min(timeout,25)},timeout=timeout+20)
    if out.get('exitCode')!=0:raise RuntimeError(str(out)[-3500:])
    return out.get('stdout','')
def close(slot):
    name=f'qwen-causal64-20261206-{slot}';ident=pod(slot)
    rows=api.safe_pods(api.call(['pod','list','--all']));matches=[r for r in rows if r['id']==ident]
    if matches:
        assert matches[0]['name']==name
        if matches[0].get('desiredStatus') not in ['EXITED','STOPPED']:api.call(['pod','stop',ident])
        api.call(['pod','delete',ident])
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
                    progress=json.loads(command(slot,f"import json;from pathlib import Path;p=Path({RUN!r});print(json.dumps(dict(complete=(p/'reports/ALL_ACCEPTED_AND_RETURNED.json').exists(),done=len(list(p.glob('*/CausalTokenEncoder64L1/layer_*/DONE.json'))))))"))
                    if progress['complete']:close(slot)
                except Exception as e:write(STATE/f'GUARD_STATUS_{slot}.json',dict(time=time.time(),error=str(e)[:600]))
        time.sleep(10)
    from concurrent.futures import ThreadPoolExecutor
    owned=[slot for slot in range(4) if (STATE/f'POD_{slot}.json').exists() and 'id' in json.loads((STATE/f'POD_{slot}.json').read_text()) and not (STATE/f'CLOSED_{slot}.json').exists()]
    def stop_owned(slot):
        data=json.loads((STATE/f'POD_{slot}.json').read_text());assert data['name']==f'qwen-causal64-20261206-{slot}'
        api.call(['pod','stop',data['id']],timeout=15)
        write(STATE/f'STOPPED_{slot}.json',dict(id=data['id'],time=time.time()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(stop_owned,owned))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(close,owned))
    rows=api.safe_pods(api.call(['pod','list','--all']));ids={json.loads(p.read_text()).get('id') for p in STATE.glob('POD_*.json')}
    write(STATE/'DEADLINE_CLOSEOUT.json',dict(time=time.time(),remaining=[r['id'] for r in rows if r['id'] in ids],partial_state_retained_on_existing_volume=True))
def create(slot):
    if not (STATE/'BUDGET.json').exists():
        start=time.time();write(STATE/'BUDGET.json',dict(started=start,deadline=start+3600,max_cards=4,max_hourly_USD=3.56,volume='okw90e3tfg',hard_stop=True))
        log=(STATE/'budget_guard.log').open('ab');p=subprocess.Popen([sys.executable,str(LOCAL/'control.py'),'guard'],cwd=WORKSPACE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);write(STATE/'GUARD_PROCESS.json',dict(pid=p.pid,started=start))
    name=f'qwen-causal64-20261206-{slot}';receipt=STATE/f'POD_{slot}.json';rows=api.safe_pods(api.call(['pod','list','--all']))
    matches=[r for r in rows if r.get('name')==name]
    if matches:
        assert len(matches)==1;write(receipt,matches[0]);print(json.dumps(matches[0]));return
    assert not receipt.exists(),'Uncertain prior create: inspect before retry'
    assert time.time()<json.loads((STATE/'BUDGET.json').read_text())['deadline']-300
    write(receipt,dict(status='SUBMITTING',name=name));pub=(WORKSPACE/'tmp/autodl_control/runpod_a100_ssh/id_ed25519.pub').read_text().strip()
    try:
        p=api.call(['pod','create','--name',name,'--image','runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404','--gpu-id','NVIDIA GeForce RTX 4090','--gpu-count','1','--cloud-type','SECURE','--data-center-ids','EU-RO-1','--network-volume-id','okw90e3tfg','--volume-mount-path','/workspace','--container-disk-in-gb','100','--ports','22/tcp','--env',json.dumps({'PUBLIC_KEY':pub})],timeout=85)
        safe={k:p.get(k) for k in ['id','name','desiredStatus','costPerHr','networkVolumeId','memoryInGb','vcpuCount']};write(receipt,safe)
        if safe['costPerHr'] is None or safe['costPerHr']>.89:close(slot);raise RuntimeError('Card exceeds approved budget; closed')
        print(json.dumps(safe))
    except Exception as e:write(STATE/f'CREATE_ERROR_{slot}.json',dict(error=str(e)[:1000],time=time.time()));raise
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
 lf=json.loads(Path('/workspace/streaming_hd/ours/history_current_query_seed43_20261203/SPLIT.json').read_text())
 sc=json.loads(Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203/SPLIT.json').read_text())
 lf['domains']['Science']=sc['domains']['Science'];(s/'SPLIT.json').write_text(json.dumps(lf))
 (r/'BUDGET.json').write_text({(STATE/'BUDGET.json').read_text()!r})
 tasks=[dict(domain=d,layer=l) for l in range(1,65) for d in ['Logic','Factuality','Science']];(r/'control/tasks.json').write_text(json.dumps(tasks))
else:assert (s/'SPLIT.json').exists()
cmd="python3 -m venv --system-site-packages /opt/causal_venv && /opt/causal_venv/bin/pip install scikit-learn==1.7.2 && /opt/causal_venv/bin/python -u "+str(s/'worker.py')+" gate && /opt/causal_venv/bin/python -u "+str(s/'controller.py')+" "+str(slot)
p=subprocess.Popen(['bash','-lc',cmd],stdout=(r/'logs'/('controller_'+str(slot)+'.log')).open('ab'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}})
print(json.dumps(dict(slot=slot,pid=p.pid,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True),host_cpus=os.cpu_count())))
'''
    print(command(slot,code));write(STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=pod(slot)))
def status(slot):
    code=f'''import json,time,subprocess
from pathlib import Path
r=Path({RUN!r});s=Path({REMOTE!r});p=r/'control'/('LIVE_'+str({slot})+'.json')
out=dict(time=time.time(),live=json.loads(p.read_text()) if p.exists() else None,gate=json.loads((r/'reports/MODEL_GATE.json').read_text()) if (r/'reports/MODEL_GATE.json').exists() else None,done=len(list(r.glob('*/CausalTokenEncoder64L1/layer_*/DONE.json'))),updates=[dict(path=str(f.relative_to(r)),**json.loads(f.read_text())) for f in r.glob('*/CausalTokenEncoder64L1/layer_*/FIRST_UPDATE.json')],epochs=[dict(path=str(f.relative_to(r)),**json.loads(f.read_text())) for f in r.glob('*/CausalTokenEncoder64L1/layer_*/PROGRESS.json')],exits=[json.loads(f.read_text()) for f in (r/'control').glob('EXIT_*.json')],logs={{f.name:f.read_text(errors='replace')[-1800:] for f in (r/'logs').glob('*.log') if f.stat().st_mtime>time.time()-120}},gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True))
print(json.dumps(out))'''
    out=command(slot,code);write(STATE/f'STATUS_{slot}.json',json.loads(out));print(out)
def repair_before_fit(slot):
    for name in ['encoder.py','worker.py','controller.py','config.json']:
        data=base64.b64encode((LOCAL/name).read_bytes()).decode()
        command(slot,"import base64;from pathlib import Path;p=Path("+repr(REMOTE+'/'+name)+");p.write_bytes(base64.b64decode("+repr(data)+"))")
    code="import subprocess,os,json;from pathlib import Path;r=Path("+repr(RUN)+");s=Path("+repr(REMOTE)+");assert not list(r.glob('*/CausalTokenEncoder64L1/layer_*/FIRST_UPDATE.json'));cmd='/opt/causal_venv/bin/python -u '+str(s/'worker.py')+' gate && /opt/causal_venv/bin/python -u '+str(s/'controller.py')+' '+str("+str(slot)+");p=subprocess.Popen(['bash','-lc',cmd],stdout=(r/'logs'/('controller_'+str("+str(slot)+")+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'});print(json.dumps(dict(pid=p.pid,slot="+str(slot)+")))"
    print(command(slot,code));write(STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=pod(slot),pre_fit_interface_repaired=True))
if __name__=='__main__':
    action=sys.argv[1]
    if action=='guard':guard()
    else:globals()[action](int(sys.argv[2]))
