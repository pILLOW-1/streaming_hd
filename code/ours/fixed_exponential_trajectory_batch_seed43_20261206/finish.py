"""Finite local once-TEST/acceptance/return driver for this authorized hour."""
import json,time,sys,subprocess
from pathlib import Path
import control as c
domains=['Logic','Factuality','Science'];started={};returned=set()
while time.time()<json.loads((c.STATE/'BUDGET.json').read_text())['deadline']-70:
 slots=[i for i in range(4) if (c.STATE/f'POD_{i}.json').exists() and json.loads((c.STATE/f'POD_{i}.json').read_text()).get('id') and not (c.STATE/f'CLOSED_{i}.json').exists()]
 if not slots:break
 try:
  raw=c.command(slots[0],f'''import json,time
from pathlib import Path
r=Path({c.RUN!r});arm='FixedExponentialTrajectoryBatch';print(json.dumps(dict(time=time.time(),domains={{d:dict(done=len(list((r/d/arm).glob('layer_*/DONE.json'))),accepted=(r/d/arm/'INDEPENDENT_ACCEPTANCE.json').exists(),test_started=(r/d/arm/'TEST_STARTED.json').exists()) for d in {domains!r}}},live={{p.name:json.loads(p.read_text()) for p in (r/'control').glob('LIVE_*.json')}},exits=[json.loads(p.read_text()) for p in (r/'control').glob('EXIT_*.json') if json.loads(p.read_text()).get('returncode')!=0])))''')
  state=json.loads(raw);c.write(c.STATE/'FINISH_STATUS.json',state)
  for d,v in state['domains'].items():
   if v['accepted'] and d not in returned:
    value=json.loads(c.command(slots[0],f"from pathlib import Path;print(Path({(c.RUN+'/'+d+'/FixedExponentialTrajectoryBatch/INDEPENDENT_ACCEPTANCE.json')!r}).read_text())"));assert value['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED';c.write(c.STATE.parent/'result'/(d+'.json'),value);returned.add(d);c.write(c.STATE/('RETURNED_'+d+'.json'),dict(time=time.time(),metrics=value['metrics'],selection=value['selection']))
   if v['done']==64 and not v['accepted'] and d not in started:
    live=state['live'];candidates=[]
    for slot in slots:
     row=live.get(f'LIVE_{slot}.json')
     if row and time.time()-row['time']<90:
      total,used,_=map(float,row['gpu'].split(','));free=total-used;headroom=row['host_limit']-row['host_working']
      if free>3000 and headroom>6*2**30:candidates.append((len(row['active']),-free,slot))
    if candidates:
     slot=min(candidates)[2]
     code=f'''import subprocess,json,os
from pathlib import Path
r=Path({c.RUN!r});s=Path({c.REMOTE!r});d={d!r};marker=r/'control'/('FINALIZING_'+d+'.json');assert not marker.exists(),'Inspect existing finalizer, no duplicate TEST'
shell='/opt/causal_venv/bin/python -u '+str(s/'worker.py')+' finalize '+d+' && /opt/causal_venv/bin/python -u '+str(s/'accept.py')+' '+d
p=subprocess.Popen(['bash','-lc',shell],stdout=(r/'logs'/('finalize_'+d+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}});marker.write_text(json.dumps(dict(pid=p.pid,slot={slot},domain=d)));print(marker.read_text())'''
     started[d]=json.loads(c.command(slot,code));c.write(c.STATE/('FINALIZER_'+d+'.json'),started[d])
  if len(returned)==3:
   c.command(slots[0],f"from pathlib import Path;Path({(c.RUN+'/reports/ALL_ACCEPTED_AND_RETURNED.json')!r}).write_text({json.dumps(dict(status='ALL_THREE_ACCEPTED_RETURNED',domains=domains))!r})")
   c.write(c.STATE/'ALL_ACCEPTED_AND_RETURNED.json',dict(time=time.time(),domains=domains));break
 except Exception as e:c.write(c.STATE/'FINISH_DRIVER_ERROR.json',dict(time=time.time(),error=str(e)[-1800:]))
 time.sleep(15)
c.write(c.STATE/'FINITE_DRIVER_EXIT.json',dict(time=time.time(),returned=sorted(returned),started=started))
