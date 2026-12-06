"""Finite local saved-numeric return and early teardown, within the approved hour."""
import json,time,sys
from pathlib import Path
import control as c
returned=set()
while time.time()<json.loads((c.STATE/'BUDGET.json').read_text())['deadline']-30:
 slots=[i for i in [1,0,2,3] if (c.STATE/f'POD_{i}.json').exists() and not (c.STATE/f'CLOSED_{i}.json').exists()]
 if not slots:break
 slot=slots[0]
 try:
  code="import json,time;from pathlib import Path;r=Path("+repr(c.RUN)+");print(json.dumps(dict(time=time.time(),domains={d:dict(done=len(list((r/d).glob('layer_*/DONE.json'))),accepted=(r/d/'INDEPENDENT_ACCEPTANCE.json').exists()) for d in ['Logic','Factuality','Science']},live=[json.loads(p.read_text()) for p in (r/'control').glob('LIVE_*.json')],exits=[json.loads(p.read_text())for p in (r/'control').glob('EXIT_*.json') if json.loads(p.read_text())['returncode']!=0])))"
  state=json.loads(c.command(slot,code));c.write(c.STATE/'FINISH_STATUS.json',state)
  for d,row in state['domains'].items():
   if row['accepted'] and d not in returned:
    text=c.command(slot,"from pathlib import Path;print(Path("+repr(c.RUN+'/'+d+'/INDEPENDENT_ACCEPTANCE.json')+").read_text())")
    value=json.loads(text);assert value['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'
    c.write(c.STATE.parent/'result'/(d+'.json'),value)
    layers=json.loads(c.command(slot,"from pathlib import Path;print(Path("+repr(c.RUN+'/'+d+'/ALL_LAYERS.json')+").read_text())"))
    c.write(c.STATE.parent/'result'/(d+'_all_layers.json'),layers);returned.add(d)
    c.write(c.STATE/('RETURNED_'+d+'.json'),dict(time=time.time()))
  if len(returned)==3:
   c.write(c.STATE/'ALL_ACCEPTED_AND_RETURNED.json',dict(time=time.time(),domains=sorted(returned)))
   c.command(slot,"from pathlib import Path;Path("+repr(c.RUN+'/reports/ALL_ACCEPTED_AND_RETURNED.json')+").write_text('{}')")
   for i in slots:c.close(i)
   break
 except Exception as e:c.write(c.STATE/'FINISH_DRIVER_ERROR.json',dict(time=time.time(),error=str(e)[-1800:]))
 time.sleep(12)
c.write(c.STATE/'FINITE_DRIVER_EXIT.json',dict(time=time.time(),returned=sorted(returned)))
