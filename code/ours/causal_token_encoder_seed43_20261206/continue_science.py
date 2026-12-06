"""Human-authorized Science-only full-state continuation; one finite paid card."""
import json,time,sys,subprocess,os,hashlib
from pathlib import Path
import control as c
c.STATE=c.STATE/'continuation_20261206';c.STATE.mkdir(parents=True,exist_ok=True)
STATE=c.STATE
def write(name,v):c.write(STATE/name,v)
def close():
    import msvcrt
    with (STATE/'close.lock').open('a+b') as lock:
        lock.write(b'0');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        if (STATE/'POD_0.json').exists() and json.loads((STATE/'POD_0.json').read_text()).get('id'):
            c.close(0)
def guard():
    deadline=json.loads((STATE/'BUDGET.json').read_text())['deadline']
    while time.time()<deadline-20:
        if (STATE/'RESULT_RETURNED.json').exists() or (STATE/'CLOSED_0.json').exists():break
        time.sleep(3)
    for attempt in range(5):
        try:
            close();rows=c.api.safe_pods(c.api.call(['pod','list','--all']))
            ident=json.loads((STATE/'POD_0.json').read_text()).get('id')
            assert not any(r['id']==ident for r in rows)
            write('FINAL_TEARDOWN.json',dict(time=time.time(),id=ident,absent=True,network_volume_retained=True));return
        except Exception as e:write('GUARD_ERROR.json',dict(time=time.time(),error=str(e)[:1200]));time.sleep(3)
    raise RuntimeError('Owned pod teardown requires attention')
def create():
    assert not (STATE/'BUDGET.json').exists(),'Inspect existing continuation before creating'
    start=time.time();write('BUDGET.json',dict(started=start,deadline=start+3600,max_cards=1,max_hourly_USD=.89,volume='okw90e3tfg',hard_stop=True,human_authorization='2026-12-06: finish Science; same two remaining layers and original frozen TEST'))
    log=(STATE/'guard.log').open('ab');p=subprocess.Popen([sys.executable,__file__,'guard'],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    write('GUARD_PROCESS.json',dict(pid=p.pid,time=time.time()))
    c.create(0)
def stage():
    expected={name:hashlib.sha256((c.LOCAL/name).read_bytes()).hexdigest() for name in ['worker_io4.py','encoder.py','config.json','accept.py']}
    code=f'''import json,hashlib,subprocess,os,time,fcntl
from pathlib import Path
s=Path({c.REMOTE!r});r=Path({c.RUN!r});out=r/'Science/CausalTokenEncoder64L1'
expected={expected!r}
assert all(hashlib.sha256((s/k).read_bytes()).hexdigest()==v for k,v in expected.items())
assert not (out/'TEST_STARTED.json').exists(), 'Inspect TEST artifacts before continuation'
missing=[i for i in range(1,65) if not (out/f'layer_{{i:02d}}/DONE.json').exists()]
assert missing==[62,64],missing
for i in missing:
 with (out/f'layer_{{i:02d}}/.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
attempt=r/'control/continuation_20261206';attempt.mkdir(exist_ok=True)
assert not (attempt/'STARTED.json').exists(),'Never duplicate continuation'
old=r/'BUDGET.json';(attempt/'PREVIOUS_BUDGET.json').write_bytes(old.read_bytes());old.write_text({(STATE/'BUDGET.json').read_text()!r})
assert not (r/'STOP').exists(),'Inspect stop provenance'
(attempt/'STARTED.json').write_text(json.dumps(dict(time=time.time(),missing=missing,source_sha256=expected)))
shell="set -e; python3 -m venv --system-site-packages /opt/causal_venv; /opt/causal_venv/bin/pip install scikit-learn==1.7.2; "
assert int(Path('/sys/fs/cgroup/memory/memory.limit_in_bytes').read_text())>=80000000000
for layer in missing:shell+='/opt/causal_venv/bin/python -u '+str(s/'worker_io4.py')+' fit Science '+str(layer)+' > '+str(r/'logs'/('continuation_science_'+str(layer)+'.log'))+' 2>&1 & p'+str(layer)+'=$!; '
shell+='wait $p62; wait $p64; '
shell+='/opt/causal_venv/bin/python -u '+str(s/'worker_io4.py')+' finalize Science; /opt/causal_venv/bin/python -u '+str(s/'accept.py')+' Science'
p=subprocess.Popen(['bash','-lc',shell],stdout=(r/'logs/continuation_science_20261206.log').open('ab'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}})
print(json.dumps(dict(pid=p.pid,missing=missing,source_sha256=expected)))
'''
    value=json.loads(c.command(0,code));write('STAGED.json',value);print(json.dumps(value))
def status():
    code=f'''import json,time,subprocess
from pathlib import Path
r=Path({c.RUN!r});o=r/'Science/CausalTokenEncoder64L1'
v=dict(time=time.time(),done=len(list(o.glob('layer_*/DONE.json'))),layers={{str(i):json.loads((o/f'layer_{{i:02d}}/PROGRESS.json').read_text()) for i in [62,64]}},test_started=(o/'TEST_STARTED.json').exists(),test_complete=(o/'TEST_COMPLETE.json').exists(),accepted=(o/'INDEPENDENT_ACCEPTANCE.json').exists(),logs={{p.name:p.read_text(errors='replace')[-2000:] for p in (r/'logs').glob('continuation_science*.log')}},gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True));print(json.dumps(v))'''
    v=json.loads(c.command(0,code));write('STATUS.json',v);print(json.dumps(v))
def fetch():
    value=json.loads(c.command(0,f"from pathlib import Path;print(Path({(c.RUN+'/Science/CausalTokenEncoder64L1/INDEPENDENT_ACCEPTANCE.json')!r}).read_text())"))
    assert value['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'
    target=STATE.parent.parent/'result/Science.json';c.write(target,value)
    evidence=json.loads(c.command(0,f'''import json,time
from pathlib import Path
r=Path({c.RUN!r});o=r/'Science/CausalTokenEncoder64L1'
print(json.dumps(dict(time=time.time(),all64_done=len(list(o.glob('layer_*/DONE.json'))),remaining_layers={{str(i):json.loads((o/f'layer_{{i:02d}}/DONE.json').read_text()) for i in [62,64]}},frozen=json.loads((o/'FROZEN.json').read_text()),test_started=json.loads((o/'TEST_STARTED.json').read_text()),test_complete=json.loads((o/'TEST_COMPLETE.json').read_text()),log_bytes={{p.name:p.stat().st_size for p in (r/'logs').glob('continuation_science*.log')}},budget=json.loads((r/'BUDGET.json').read_text()))))'''))
    write('FINAL_SCIENCE_EVIDENCE.json',evidence)
    write('RESULT_RETURNED.json',dict(time=time.time(),result=str(target),metrics=value['metrics'],selection=value['selection']))
    close();print(json.dumps(dict(metrics=value['metrics'],selection=value['selection'])))
if __name__=='__main__':globals()[sys.argv[1]]()
