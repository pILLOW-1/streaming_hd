import control as c
import json,time,base64,concurrent.futures

def main():
 files={n:base64.b64encode((c.LOCAL/n).read_bytes()).decode()for n in ['worker.py','state_snapshots.py','controller_fast.py','continuation_gate.py']}
 code='''import json,base64,hashlib,subprocess,os
from pathlib import Path
s=Path(SOURCE);r=Path(RUN);archive=s/'source_archive_round1';archive.mkdir(exist_ok=False)
for name,b64 in FILES.items():
 p=s/name
 if p.exists():(archive/name).write_bytes(p.read_bytes())
 q=s/(name+'.r2');q.write_bytes(base64.b64decode(b64));q.replace(p)
assert hashlib.sha256((s/'SPLIT.json').read_bytes()).hexdigest()=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124'
(r/'BUDGET.json').write_text(__BUDGET__)
done=[i for i in range(1,65)if(r/'Science/prefix'/f'layer_{i:02d}/DONE.json').exists()]
assert not(r/'Science/prefix/TEST_STARTED.json').exists()
print(json.dumps(dict(done=done,remaining=[i for i in range(1,65)if i not in done],TEST_started=False)))
'''.replace('SOURCE',repr(c.REMOTE)).replace('RUN',repr(c.RUN)).replace('FILES',repr(files)).replace('__BUDGET__',repr((c.STATE/'BUDGET.json').read_text()))
 print(c.command(0,code),flush=True)
 def boot(slot):
  cmd='python3 -m venv --system-site-packages /opt/causal_venv && /opt/causal_venv/bin/pip install scikit-learn==1.7.2 && '
  if slot==0:cmd+=f'/opt/causal_venv/bin/python -u {c.REMOTE}/continuation_gate.py && '
  else:cmd+=f'while [ ! -f {c.RUN}/reports/ROUND2_CONTINUATION_GATE.json ]; do sleep 1; done; '
  cmd+=f'/opt/causal_venv/bin/python -u {c.REMOTE}/controller_fast.py {slot}'
  code=f"import subprocess,os,json;from pathlib import Path;p=subprocess.Popen(['bash','-lc',{cmd!r}],stdin=subprocess.DEVNULL,stdout=Path({c.RUN!r}+'/logs/round2_controller_{slot}.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}});print(json.dumps(dict(pid=p.pid,slot={slot})))"
  return c.command(slot,code)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as ex:
  for result in ex.map(boot,[0,1]):print(result,flush=True)

if __name__=='__main__':main()
