"""Close an actually idle owned card once every candidate is already claimed."""
import json,sys
import control as c
slot=int(sys.argv[1])
code=r'''from pathlib import Path
import json,time,os,signal,fcntl
r=Path(__RUN__);s=Path(__REMOTE__);slot=__SLOT__
with (r/'control/queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);p=r/'control'/f'LIVE_{slot}.json';live=json.loads(p.read_text());assert len(list((r/'control').glob('CLAIM_*.json')))==192
 assert all((r/x['task']['domain']/'FixedExponentialTrajectoryBatch'/f"layer_{x['task']['layer']:02d}/DONE.json").exists() for x in live['active'])
 for f in (r/'control').glob('CLAIM_*.json'):
  v=json.loads(f.read_text());t=v['task']
  if v['slot']==slot:assert (r/t['domain']/'FixedExponentialTrajectoryBatch'/f"layer_{t['layer']:02d}/DONE.json").exists()
 for f in (r/'control').glob('FINALIZING_*.json'):
  v=json.loads(f.read_text())
  if v['slot']==slot:assert (r/v['domain']/'FixedExponentialTrajectoryBatch/INDEPENDENT_ACCEPTANCE.json').exists()
 found=[]
 for f in Path('/proc').iterdir():
  if not f.name.isdigit():continue
  try:cmd=f.joinpath('cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if any(str(s/n).encode() in cmd for n in ['controller.py','controller_cache_v2.py']) and str(slot).encode() in cmd:found.append(int(f.name))
 assert len(found)<=1,found
 if found:os.kill(found[0],signal.SIGTERM)
 else:assert (r/'control'/f'CONTROLLER_EXIT_{slot}.json').exists()
 live.update(time=0,retiring=True,active=[]);p.write_text(json.dumps(live))
print(json.dumps(dict(slot=slot,all_claimed=True,active_layers=0,own_claims_complete=True,worker_signals_sent=0,time=time.time())))
'''.replace('__RUN__',repr(c.RUN)).replace('__REMOTE__',repr(c.REMOTE)).replace('__SLOT__',str(slot))
v=json.loads(c.command(slot,code));c.write(c.STATE/f'EARLY_IDLE_CARD_{slot}.json',v);c.close(slot);print(json.dumps(v))
