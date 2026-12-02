from pathlib import Path
import sys,json,hashlib,base64
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
names=['worker_cont.py','controller_v5.py','tail_continuation_driver.py'];pins={n:hashlib.sha256((root/'code'/n).read_bytes()).hexdigest()for n in names};files={n:base64.b64encode((root/'code'/n).read_bytes()).decode()for n in names}
script='''from pathlib import Path
import json,hashlib,base64,os,subprocess
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');pins=PINS
assert not(root/'control/TAIL_CONTINUATION_LAUNCH.json').exists()
for name,encoded in FILES.items():
 raw=base64.b64decode(encoded);assert hashlib.sha256(raw).hexdigest()==pins[name];p=root/'code'/name
 if p.exists():assert p.read_bytes()==raw
 else:
  q=p.with_suffix('.pending');q.write_bytes(raw);q.replace(p)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');p=subprocess.Popen(['nohup','/opt/ss_venv/bin/python','-u',str(root/'code/tail_continuation_driver.py')],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs/tail_continuation_driver.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(PID=p.pid,pins=pins);(root/'control/TAIL_CONTINUATION_LAUNCH.json').write_text(json.dumps(v));print(json.dumps(v))
'''.replace('PINS',repr(pins)).replace('FILES',repr(files));print(r.python(0,script,35));(root/'runtime/TAIL_DRIVER_SOURCE_PINS.json').write_text(json.dumps(pins,indent=2)+'\n')
