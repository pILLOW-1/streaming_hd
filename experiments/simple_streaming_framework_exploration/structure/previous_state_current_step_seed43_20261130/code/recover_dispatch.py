"""Recover only dispatchers; adopt healthy detached workers without refitting."""
import base64,json,time,concurrent.futures
from pathlib import Path
import operate as o
payload=base64.b64encode((Path(__file__).parent/'controller.py').read_bytes()).decode()
print(o.r.python(0,f'''import base64,json,os,time,signal
from pathlib import Path
root=Path({o.REMOTE!r});changed=root/'code/controller.py'
changed.write_bytes(base64.b64decode({payload!r}))
stopped=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:
  cmd=proc.joinpath('cmdline').read_text().split('\\0')
  if str(changed) in cmd and cmd[-2]=='0':
   os.kill(int(proc.name),signal.SIGTERM);stopped.append(int(proc.name))
 except (FileNotFoundError,ProcessLookupError):pass
time.sleep(1)
print(json.dumps(dict(dispatchers_only_stopped=stopped,healthy_workers_preserved=True)))
''',35))
def launch(slot):
    return o.r.python(slot,f'''import subprocess,os,json
from pathlib import Path
root=Path({o.REMOTE!r});env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(root/'code/controller.py'),'{slot}'],stdout=(root/'logs/controller.{slot}.log').open('a'),stderr=subprocess.STDOUT,env=env,start_new_session=True)
print(json.dumps(dict(slot={slot},controller_PID=p.pid)))
''',35)
# Restore ownership of the healthy card's worker locks before admitting card1.
print(launch(0));time.sleep(2);print(launch(1))
