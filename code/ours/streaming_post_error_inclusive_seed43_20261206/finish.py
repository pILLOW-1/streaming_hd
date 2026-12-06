"""Finite numeric return and immediate closeout within the approved hour."""
import time,json,sys,concurrent.futures
from pathlib import Path
import control as c
E=c.STATE.parent;R=E/'result';R.mkdir(exist_ok=True);deadline=json.loads((c.STATE/'BUDGET.json').read_text())['deadline'];seen=set();errors=[]
for p in R.glob('*.json'):
 if p.stem in {d+'.'+l for d in ['Logic','Factuality','Science']for l in ['step','prefix']}:seen.add(p.stem)
try:
 while time.time()<deadline-35:
  code="""from pathlib import Path
import json,sys
sys.path.insert(0,SOURCE);import retire_e;retire_e.run()
p=Path(RUN);v={f.stem:json.loads(f.read_text())for f in(p/'reports').glob('*.json')if f.stem.split('.')[-1]in['step','prefix']};print(json.dumps(dict(reports=v,done={d+'.'+l:len(list((p/d/l).glob('layer_*/DONE.json')))for d in ['Logic','Factuality','Science']for l in ['step','prefix']})))""".replace('SOURCE',repr(c.REMOTE)).replace('RUN',repr(c.RUN))
  slot=next((i for i in range(4)if(c.STATE/f'POD_{i}.json').exists()and not(c.STATE/f'CLOSED_{i}.json').exists()),None)
  if slot is None:break
  try:
   status=json.loads(c.command(slot,code));(c.STATE/'FINISH_STATUS.json').write_text(json.dumps(dict(time=time.time(),**status),indent=2))
   for name,v in status['reports'].items():
    assert v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'and v['candidate_layers']==64 and v['TEST_calls']==1
    if name not in seen:(R/(name+'.json')).write_text(json.dumps(v,indent=2)+'\n');seen.add(name)
   (R/'index.json').write_text(json.dumps(dict(status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(seen)==6 else'PARTIAL_INDEPENDENTLY_ACCEPTED',completed=sorted(seen),TEST_extra_replay='WAIVED',mask='First confirmed Step1 inclusive and all later valid positions in TRAIN VAL TEST'),indent=2)+'\n')
   if len(seen)==6:
    c.command(slot,"from pathlib import Path;import json,time;p=Path("+repr(c.RUN)+");(p/'reports/ALL_ACCEPTED_AND_RETURNED.json').write_text(json.dumps(dict(time=time.time(),cells=6)))")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as ex:list(ex.map(c.close,range(4)))
    break
  except Exception as e:errors.append(dict(time=time.time(),error=str(e)[-1000:]));(c.STATE/'FINITE_RETURN_ERRORS.json').write_text(json.dumps(errors[-10:],indent=2))
  time.sleep(12)
finally:
 (c.STATE/'FINITE_RETURN_EXIT.json').write_text(json.dumps(dict(time=time.time(),completed=sorted(seen),deadline=deadline),indent=2))
