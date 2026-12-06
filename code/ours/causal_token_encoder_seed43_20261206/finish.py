"""Finite experiment closeout until the approved deadline; no separate automation."""
from pathlib import Path
import sys,time,json,subprocess,traceback
import control as c
state=c.STATE;budget=json.loads((state/'BUDGET.json').read_text());returned=set()
while time.time()<budget['deadline']-10:
    available=[i for i in range(4) if (state/f'POD_{i}.json').exists() and not (state/f'CLOSED_{i}.json').exists()]
    if not available:break
    slot=available[0]
    try:
        candidates=json.loads(c.command(slot,"from pathlib import Path;import json;r=Path("+repr(c.RUN)+");print(json.dumps([json.loads(p.read_text()) for p in (r/'control').glob('LIVE_*.json')]))"))
        candidates=[z for z in candidates if z['slot'] in available]
        if candidates:slot=max(candidates,key=lambda z:z['free_host'])['slot']
        code=f'''from pathlib import Path
import json,subprocess,os
r=Path({c.RUN!r});s=Path({c.REMOTE!r});out={{}}
busy=any((r/d/'CausalTokenEncoder64L1/FINALIZE_LAUNCHED.json').exists() and not (r/d/'CausalTokenEncoder64L1/INDEPENDENT_ACCEPTANCE.json').exists() for d in ['Logic','Factuality','Science'])
for d in ['Logic','Factuality','Science']:
 p=r/d/'CausalTokenEncoder64L1';n=len(list(p.glob('layer_*/DONE.json')));accepted=p/'INDEPENDENT_ACCEPTANCE.json';started=p/'FINALIZE_LAUNCHED.json'
 out[d]=dict(done=n,accepted=json.loads(accepted.read_text()) if accepted.exists() else None)
 if n==64 and not accepted.exists() and not started.exists() and not busy:
  cmd='/opt/causal_venv/bin/python -u '+str(s/'worker.py')+' finalize '+d+' && /opt/causal_venv/bin/python -u '+str(s/'accept.py')+' '+d
  q=subprocess.Popen(['bash','-lc',cmd],stdout=(r/'logs'/(d+'.final.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}});started.write_text(json.dumps(dict(pid=q.pid,slot={slot},time=__import__('time').time())));out[d]['finalizer_pid']=q.pid;busy=True
print(json.dumps(out))'''
        v=json.loads(c.command(slot,code));c.write(state/'CLOSEOUT_PROGRESS.json',dict(time=time.time(),domains=v))
        for domain,row in v.items():
            if row['accepted'] is not None and domain not in returned:
                public=state.parent/'result';public.mkdir(exist_ok=True);c.write(public/(domain+'.json'),row['accepted']);returned.add(domain)
        if len(returned)==3:
            c.command(slot,"from pathlib import Path;Path("+repr(c.RUN+'/reports/ALL_ACCEPTED_AND_RETURNED.json')+").write_text('{}')")
            c.write(state/'ALL_ACCEPTED_AND_RETURNED.json',dict(time=time.time(),domains=sorted(returned)));break
    except Exception as e:c.write(state/'FINISH_STATUS.json',dict(time=time.time(),error=str(e)[-2000:]))
    time.sleep(1 if budget['deadline']-time.time()<150 else 20)
c.write(state/'FINISH_EXIT.json',dict(time=time.time(),returned=sorted(returned),deadline=budget['deadline']))
