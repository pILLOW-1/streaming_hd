from pathlib import Path
import sys,json,subprocess,io,tarfile,base64,concurrent.futures,hashlib
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
remote='/workspace/qwen_relation/results/'+root.name
def boot(i):r.boot(i)
def stage(i):
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz')as tar:
  for p in(root/'code').rglob('*'):
   if p.is_file()and'__pycache__'not in p.parts:tar.add(p,arcname='code/'+p.relative_to(root/'code').as_posix())
 script=r'''from pathlib import Path
import json,base64,tarfile,io,os,subprocess
root=Path(REMOTE);root.mkdir(exist_ok=True)
for name in ['logs','control','reports']:(root/name).mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)),mode='r:gz')as tar:
 for p in tar.getmembers():assert p.name.startswith('code/')and'..'not in p.name and not p.issym()and not p.islnk()
 tar.extractall(root)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd='python3 -m venv --system-site-packages /opt/ss_venv && /opt/ss_venv/bin/pip install scikit-learn==1.7.2 > /tmp/prefix_adapter_install.log 2>&1'
if SLOT==0:cmd+=' && exec /opt/ss_venv/bin/python -u '+str(root/'code/worker.py')+' gate'
p=subprocess.Popen(['nohup','bash','-lc',cmd],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs'/('setup.'+str(SLOT)+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps({'slot':SLOT,'setup_PID':p.pid}))
'''.replace('REMOTE',repr(remote)).replace('BLOB',repr(base64.b64encode(buf.getvalue()).decode())).replace('SLOT',str(i))
 print(r.python(i,script,35))
def launch(i):
 script=r'''from pathlib import Path
import json,os,subprocess,hashlib
root=Path(REMOTE);gate=json.loads((root/'reports/MODEL_GATE.json').read_text());assert gate['status']=='PASS'
assert gate['worker_SHA256']==hashlib.sha256((root/'code/worker.py').read_bytes()).hexdigest()and gate['reader_SHA256']==hashlib.sha256((root/'code/reader.py').read_bytes()).hexdigest()
assert(root/'reports/SOURCE_IDENTITY_GATE.json').exists();assert(root/'reports/STORAGE_PREFLIGHT.json').exists()
freeze=json.loads((root/'code/SOURCE_FREEZE.json').read_text());assert all(hashlib.sha256((root/'code'/n).read_bytes()).hexdigest()==h for n,h in freeze.items())
receipt=root/'control'/('LAUNCH_'+str(SLOT)+'.json');assert not receipt.exists(),'No duplicate controller launch'
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.Popen(['nohup','/opt/ss_venv/bin/python','-u',str(root/'code/controller.py'),str(SLOT)],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs'/('controller.'+str(SLOT)+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
v={'slot':SLOT,'PID':p.pid,'worker_SHA256':gate['worker_SHA256'],'reader_SHA256':gate['reader_SHA256']};receipt.write_text(json.dumps(v));print(json.dumps(v))
'''.replace('REMOTE',repr(remote)).replace('SLOT',str(i));v=json.loads(r.python(i,script,35));(r.STATE/f'LAUNCH_{i}.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
if __name__=='__main__':
 action=sys.argv[1];slots=list(map(int,sys.argv[2:]))or list(range(4))
 if action=='stage':
  for i in slots:stage(i)
 else:
  with concurrent.futures.ThreadPoolExecutor(len(slots))as ex:
   for x in ex.map(globals()[action],slots):pass
