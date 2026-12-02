from pathlib import Path
import sys,json,hashlib,base64,concurrent.futures
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');code=root/'code';sys.path.insert(0,str(code));import runpod_control as r
new=code/'controller_v3.py'
pin=hashlib.sha256(new.read_bytes()).hexdigest()
oldsha=hashlib.sha256((code/'controller_v2.py').read_bytes()).hexdigest();worker=hashlib.sha256((code/'worker.py').read_bytes()).hexdigest();reader=hashlib.sha256((code/'reader.py').read_bytes()).hexdigest()
stage="from pathlib import Path\nimport base64,hashlib\np=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202/code/controller_v3.py');raw=base64.b64decode("+repr(base64.b64encode(new.read_bytes()).decode())+");tmp=p.with_suffix('.pending');tmp.write_bytes(raw);tmp.replace(p);assert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(pin)+"\nprint('Atomic control stage PASS')"
assert 'PASS'in r.python(0,stage,30)
assert json.loads(r.python(0,"from pathlib import Path;import json;print((Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202/reports/HOST_BANK_GATE.json')).read_text())",30))['status'].startswith('PASS_')
script=r'''from pathlib import Path
import os,signal,json,time,base64,hashlib
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;assert hashlib.sha256((root/'code/controller_v2.py').read_bytes()).hexdigest()==OLDSHA
new=root/'code/controller_v3.py';raw=base64.b64decode(BLOB);assert hashlib.sha256(raw).hexdigest()==NEWSHA
assert new.read_bytes()==raw
(root/'control/GLOBAL_RECOVERY_HOLD').touch(exist_ok=True)
launch=json.loads((root/'control'/f'LAUNCH_{slot}.json').read_text());pid=launch['PID'];proc=Path('/proc')/str(pid);alive=proc.exists()
if alive:
 args=(proc/'cmdline').read_bytes().split(bytes([0]));assert str(root/'code/controller_v2.py').encode()in args and str(slot).encode()in args;os.kill(pid,signal.SIGSTOP)
active=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  stat=(p/'stat').read_text().split();args=(p/'cmdline').read_bytes().split(bytes([0]))
  if int(stat[3])!=pid or not any(str(root/'code'/n).encode()in args for n in ['worker.py','worker_v2.py']):continue
  j=next(args.index(str(root/'code'/n).encode())for n in ['worker.py','worker_v2.py']if str(root/'code'/n).encode()in args);assert args[j+1]==b'fit';d=args[j+2].decode();l=int(args[j+3]);assert d in ['Logic','Factuality']and 1<=l<=64
  active.append(dict(domain=d,layer=l,pid=int(p.name)))
 except(FileNotFoundError,ProcessLookupError):pass
v=dict(slot=slot,old_controller_PID=pid,old_alive=alive,preserved_workers=active,time=time.time(),worker_SHA256=hashlib.sha256((root/'code/worker.py').read_bytes()).hexdigest(),reader_SHA256=hashlib.sha256((root/'code/reader.py').read_bytes()).hexdigest())
(root/'control'/f'CONTROLLER_RECOVERY_CAPTURE_{slot}.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('OLDSHA',repr(oldsha)).replace('NEWSHA',repr(pin)).replace('BLOB',repr(base64.b64encode(new.read_bytes()).decode()))
with concurrent.futures.ThreadPoolExecutor(4)as ex:captures=list(ex.map(lambda i:json.loads(r.python(i,script.replace('SLOT',str(i)),35)),range(4)))
assert all(x['worker_SHA256']==worker and x['reader_SHA256']==reader for x in captures)
all_pairs=[(a['domain'],a['layer'])for x in captures for a in x['preserved_workers']];assert len(all_pairs)==len(set(all_pairs))
for x in captures:
 i=x['slot'];restart=r'''from pathlib import Path
import os,signal,json,subprocess,time
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;capture=CAPTURE;pid=capture['old_controller_PID'];proc=Path('/proc')/str(pid)
if capture['old_alive']:
 assert str(root/'code/controller_v2.py').encode()in(proc/'cmdline').read_bytes().split(bytes([0]));os.kill(pid,signal.SIGKILL)
 for _ in range(40):
  if not proc.exists()or(proc/'stat').read_text().split()[2]=='Z':break
  time.sleep(.05)
 else:raise RuntimeError('Old controller did not exit')
(root/'control'/f'RECOVERY_READY_{slot}.json').unlink(missing_ok=True)
(root/'control'/f'RECOVER_{slot}.json').write_text(json.dumps(capture['preserved_workers']))
old=root/'control'/f'LAUNCH_{slot}.json';backup=root/'control'/f'LAUNCH_BEFORE_HOST_{slot}.json';assert not backup.exists();backup.write_bytes(old.read_bytes())
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');p=subprocess.Popen(['nohup','/opt/ss_venv/bin/python','-u',str(root/'code/controller_v3.py'),str(slot)],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs'/f'controller_v3.{slot}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(slot=slot,PID=p.pid,entry='controller_v3.py',previous_controller_PID=pid,worker_SHA256=capture['worker_SHA256'],reader_SHA256=capture['reader_SHA256']);old.write_text(json.dumps(v));print(json.dumps(v))
'''.replace('SLOT',str(i)).replace('CAPTURE',repr(x))
 v=json.loads(r.python(i,restart,35));(root/'runtime'/f'LAUNCH_{i}.json').write_text(json.dumps(v,indent=2)+'\n')
check=r'''from pathlib import Path
import json,time
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');ready=[];deadline=time.monotonic()+15
while not all((root/'control'/f'RECOVERY_READY_{i}.json').exists()for i in range(4)):
 assert time.monotonic()<deadline,'Controller adoption not ready';time.sleep(.1)
for i in range(4):
 p=root/'control'/f'RECOVERY_READY_{i}.json';assert p.exists(),str(p);ready.append(json.loads(p.read_text()))
seen=[(a['domain'],a['layer'])for x in ready for a in x['active']];assert len(seen)==len(set(seen));(root/'control/GLOBAL_RECOVERY_HOLD').unlink();print(json.dumps(ready))
'''
ready=json.loads(r.python(0,check,30))
v=dict(status='ALL_CONTROLLERS_REPLACED_EXISTING_FITS_ADOPTED_WITHOUT_SIGNALLING',reason='Additional safe parallel layers using bitwise-validated pinned-host raw token buffers; original sources and running fits preserved',old_controller_SHA256=oldsha,new_controller_SHA256=pin,scientific_worker_SHA256=worker,scientific_reader_SHA256=reader,original_source_freeze_preserved=True,captures=captures,recovery_ready=ready,restarted_or_duplicated_fits_or_replays=0,global_admission_hold_released=True)
(root/'runtime/HOST_CONTROL_CONTINUATION.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({k:v[k]for k in ['status','reason','new_controller_SHA256','global_admission_hold_released']}))
