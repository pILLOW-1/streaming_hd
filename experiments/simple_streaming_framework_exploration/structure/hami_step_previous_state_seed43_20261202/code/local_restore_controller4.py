from pathlib import Path
import sys,json,hashlib,base64,concurrent.futures,ast
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');code=root/'code';sys.path.insert(0,str(code));import runpod_control as r
c=(code/'controller_v3.py').read_text();line="                if not admits(peaks[d]):"
c=c.replace(line,line+"\n                    prior=ROOT/d/'HaMIStepPreviousState'/f'layer_{l:02d}'\n                    if(prior/'resume.pt').exists()or(prior/'WORKER_ENTRY.json').exists():continue")
ast.parse(c);(code/'controller_v4.py').write_text(c);pin=hashlib.sha256((code/'controller_v4.py').read_bytes()).hexdigest()
stage="from pathlib import Path;import base64,hashlib;p=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202/code/controller_v4.py');raw=base64.b64decode("+repr(base64.b64encode((code/'controller_v4.py').read_bytes()).decode())+");tmp=p.with_suffix('.pending');tmp.write_bytes(raw);tmp.replace(p);assert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(pin)+";print('Stage PASS')"
assert 'PASS'in r.python(0,stage,30)
# The original L42 worker is on slot1; its whole-fit lock prevents the later
# launcher on slot3 from entering training. Retire only that exact waiter.
proof=r.python(1,"from pathlib import Path;import json;p=Path('/proc/5107/cmdline');print(json.dumps(dict(alive=p.exists(),args=p.read_bytes().decode(errors='replace')if p.exists()else'',done=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202/Logic/HaMIStepPreviousState/layer_42/DONE.json').exists())))",30)
proof=json.loads(proof);assert proof['done']or(proof['alive']and'worker_v2.py'in proof['args'])
retire="""from pathlib import Path
import os,signal,json
p=Path('/proc/4980/cmdline');retired=False
if p.exists()and p.read_bytes():
 args=[x for x in p.read_bytes().split(bytes([0]))if x];assert b'/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202/code/worker_v2.py'in args and args[-3:]==[b'fit',b'Logic',b'42'];os.kill(4980,signal.SIGKILL);retired=True
print(json.dumps(dict(retired_waiter=retired,PID=4980,original_L42_PID=5107,original_state_preserved=True)))
""";retired=json.loads(r.python(3,retire,30))
capture='''from pathlib import Path
import os,signal,json,time
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;launch=json.loads((root/'control'/f'LAUNCH_{slot}.json').read_text());p=Path('/proc')/str(launch['PID'])/'cmdline'
(root/'control/GLOBAL_RECOVERY_HOLD').touch(exist_ok=True)
if p.exists():
 assert str(root/'code/controller_v3.py').encode()in p.read_bytes().split(bytes([0]));os.kill(launch['PID'],signal.SIGSTOP)
active=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  args=(p/'cmdline').read_bytes().split(bytes([0]));stat=(p/'stat').read_text().split();names=[n for n in ['worker.py','worker_v2.py','worker_host.py']if str(root/'code'/n).encode()in args]
  if not names or stat[2]=='Z':continue
  j=args.index(str(root/'code'/names[0]).encode())
  if args[j+1]!=b'fit':continue
  active.append(dict(domain=args[j+2].decode(),layer=int(args[j+3]),pid=int(p.name),entry=names[0]))
 except(FileNotFoundError,ProcessLookupError):pass
print(json.dumps(dict(slot=slot,old=launch,active=active,time=time.time())))
'''
with concurrent.futures.ThreadPoolExecutor(4)as ex:captures=list(ex.map(lambda i:json.loads(r.python(i,capture.replace('SLOT',str(i)),30)),range(4)))
(root/'runtime/OWNERSHIP_REPAIR_CAPTURE.json').write_text(json.dumps(captures,indent=2)+'\n')
pairs=[(a['domain'],a['layer'])for x in captures for a in x['active']];assert len(pairs)==len(set(pairs)),pairs
for x in captures:
 script='''from pathlib import Path
import os,signal,json,subprocess,time
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');capture=CAPTURE;slot=capture['slot'];pid=capture['old']['PID'];p=Path('/proc')/str(pid)/'cmdline'
if p.exists():
 assert str(root/'code/controller_v3.py').encode()in p.read_bytes().split(bytes([0]));os.kill(pid,signal.SIGKILL)
 for _ in range(40):
  st=Path('/proc')/str(pid)/'stat'
  if not st.exists()or st.read_text().split()[2]=='Z':break
  time.sleep(.05)
 else:raise RuntimeError('Prior controller did not exit')
ctl=root/'control';history=ctl/'history';history.mkdir(exist_ok=True)
for name in [f'FAILED_{slot}.json',f'LAUNCH_{slot}.json',f'RECOVER_{slot}.adopted.json']:
 p=ctl/name
 if p.exists():
  dest=history/(name+'.before_ownership_fix');assert not dest.exists();dest.write_bytes(p.read_bytes())
  if name.startswith('FAILED_'):p.unlink()
(ctl/f'RECOVERY_READY_{slot}.json').unlink(missing_ok=True);(ctl/f'RECOVER_{slot}.json').write_text(json.dumps(capture['active']))
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.Popen(['nohup','/opt/ss_venv/bin/python','-u',str(root/'code/controller_v4.py'),str(slot)],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs'/f'controller_v4.{slot}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(slot=slot,PID=p.pid,entry='controller_v4.py',previous_controller_PID=pid);(ctl/f'LAUNCH_{slot}.json').write_text(json.dumps(v));print(json.dumps(v))
'''.replace('CAPTURE',repr(x))
 v=json.loads(r.python(x['slot'],script,35));(root/'runtime'/f"LAUNCH_{x['slot']}.json").write_text(json.dumps(v,indent=2)+'\n')
check='''from pathlib import Path
import json,time
r=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');deadline=time.monotonic()+15
while not all((r/'control'/f'RECOVERY_READY_{i}.json').exists()for i in range(4)):
 assert time.monotonic()<deadline;time.sleep(.1)
ready=[json.loads((r/'control'/f'RECOVERY_READY_{i}.json').read_text())for i in range(4)];keys=[(a['domain'],a['layer'])for v in ready for a in v['active']];assert len(keys)==len(set(keys));(r/'control/GLOBAL_RECOVERY_HOLD').unlink();print(json.dumps(ready))
''';ready=json.loads(r.python(0,check,30));receipt=dict(status='ALL_ACTUAL_FITS_REATTACHED_GLOBAL_UNIQUE_LAYER_OWNERSHIP_RESTORED',cause='Prior adoption scan included only direct children and missed reparented workers; entry-based resource fallback also admitted existing GPU-resident entries against host budget',failed_layer='Logic43 load failed; retained any valid checkpoint and requeued same candidate',duplicate_fit_execution=False,protection='Whole-fit locks prevented duplicate optimization; waiting launchers retired',retired_waiter=retired,captures=captures,ready=ready,new_controller_SHA256=pin,host_source_freeze=json.loads((root/'runtime/HOST_BANK_SOURCE_FREEZE.json').read_text()),healthy_original_fits_preserved=True)
(root/'runtime/OWNERSHIP_REPAIR_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(status=receipt['status'],new_controller_SHA256=pin,active=len(pairs))))
