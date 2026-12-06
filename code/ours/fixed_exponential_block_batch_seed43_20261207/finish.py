"""Finite saved-result return; close all authorized cards immediately on completion."""
import control as c
import json,time,concurrent.futures
domains=['Logic','Factuality','Science'];arms=['FixedExponentialBlocks256','FixedExponentialBlocks512'];returned=set()
deadline=json.loads((c.STATE/'BUDGET.json').read_text())['deadline']
while time.time()<deadline-30:
 slots=[i for i in range(4)if(c.STATE/f'POD_{i}.json').exists()and not(c.STATE/f'CLOSED_{i}.json').exists()]
 if not slots:break
 try:
  code=f'''from pathlib import Path
import json,time
r=Path({c.RUN!r});print(json.dumps(dict(time=time.time(),cells={{d+'.'+a:dict(done=len(list((r/d/a).glob('layer_*/DONE.json'))),accepted=(r/d/a/'INDEPENDENT_ACCEPTANCE.json').exists())for d in {domains!r}for a in {arms!r}}},live={{p.name:json.loads(p.read_text())for p in(r/'control').glob('LIVE_*.json')}},failures=[json.loads(p.read_text())for p in(r/'control').glob('EXIT_*.json')if json.loads(p.read_text()).get('returncode')!=0])))'''
  v=json.loads(c.command(slots[0],code));c.write(c.STATE/'FINISH_STATUS.json',v)
  for key,item in v['cells'].items():
   if not item['accepted']or key in returned:continue
   domain,arm=key.split('.');p=c.RUN+'/'+domain+'/'+arm+'/INDEPENDENT_ACCEPTANCE.json'
   result=json.loads(c.command(slots[0],f'from pathlib import Path;print(Path({p!r}).read_text())'));assert result['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'
   c.write(c.STATE.parent/'result'/(key+'.json'),result);returned.add(key)
  c.write(c.STATE.parent/'result/index.json',dict(status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(returned)==6 else'PARTIAL_INDEPENDENTLY_ACCEPTED',completed=sorted(returned),expected_cells=6,extra_replay='WAIVED_BY_DIRECT_HUMAN'))
  if len(returned)==6:
   c.command(slots[0],f"from pathlib import Path;Path({(c.RUN+'/reports/ALL_ACCEPTED_AND_RETURNED.json')!r}).write_text('all6 accepted and returned')")
   with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:list(pool.map(c.close,slots))
   c.write(c.STATE/'ALL_ACCEPTED_AND_RETURNED.json',dict(time=time.time(),completed=sorted(returned)));break
 except Exception as e:c.write(c.STATE/'RETURN_ERROR.json',dict(time=time.time(),error=str(e)[-1500:]))
 time.sleep(15)
c.write(c.STATE/'FINITE_RETURN_EXIT.json',dict(time=time.time(),completed=sorted(returned),deadline=deadline))
