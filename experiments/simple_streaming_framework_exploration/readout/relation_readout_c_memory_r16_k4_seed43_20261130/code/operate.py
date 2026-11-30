"""Scoped local transport and state inspection for the two authorized pods."""
import sys,json,base64,tarfile,io,subprocess,concurrent.futures,hashlib
from pathlib import Path
import runpod_control as r
P=Path(__file__).resolve().parent
REMOTE='/workspace/qwen_relation/results/simple_streaming_relation_c_memory_r16_k4_seed43_20261130'

def both(code,timeout=55):
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(r.python,i,code,timeout) for i in range(2)]
        for i,j in enumerate(jobs):
            try:print(json.dumps({'slot':i,'result':j.result()}))
            except Exception as e:print(json.dumps({'slot':i,'error':str(e)}))

def stage():
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tar:
        for name in ['worker.py','controller.py','accept_saved.py','SPLIT.json']:
            tar.add(P/name,arcname='code/'+name)
    payload=base64.b64encode(archive.getvalue()).decode()
    code=f'''import base64,tarfile,io,subprocess,json,hashlib
from pathlib import Path
root=Path({REMOTE!r});root.mkdir(exist_ok=True)
for name in ['logs','control','reports']:(root/name).mkdir(exist_ok=True)
blob=base64.b64decode({payload!r})
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
 for x in t.getmembers():assert x.name.startswith('code/') and '..' not in x.name
 t.extractall(root)
cmd='python3 -m venv --system-site-packages /opt/ss_venv && /opt/ss_venv/bin/pip install scikit-learn==1.7.2 > /tmp/ss_install.log 2>&1 && /opt/ss_venv/bin/python '+str(root/'code/worker.py')+' gate > '+str(root/'logs')+'/gate.'+__import__('socket').gethostname()+'.log 2>&1'
p=subprocess.Popen(['bash','-lc',cmd],stdout=open('/tmp/ss_boot.log','a'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(setup_PID=p.pid,archive_SHA256=hashlib.sha256(blob).hexdigest(),root=str(root))))
'''
    print(json.dumps({'slot':0,'result':r.python(0,code,90)}))
    setup=f'''import subprocess,json
from pathlib import Path
root=Path({REMOTE!r});cmd='python3 -m venv --system-site-packages /opt/ss_venv && /opt/ss_venv/bin/pip install scikit-learn==1.7.2 > /tmp/ss_install.log 2>&1';p=subprocess.Popen(['bash','-lc',cmd],stdout=open('/tmp/ss_boot.log','a'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(setup_PID=p.pid)))
'''
    print(json.dumps({'slot':1,'result':r.python(1,setup,45)}))

def check():
    both(f'''import json,subprocess,os,time
from pathlib import Path
root=Path({REMOTE!r});out={{'time':time.time(),'pod':os.environ.get('RUNPOD_POD_ID')}}
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()
for f in (root/'control').glob('*.json'):
 try:out[f.name]=json.loads(f.read_text())
 except:pass
out['gate']=json.loads((root/'reports/MODEL_GATE.json').read_text()) if (root/'reports/MODEL_GATE.json').exists() else None
out['logs']={{f.name:f.read_text()[-1800:] for f in sorted((root/'logs').glob('*.log'),key=lambda x:x.stat().st_mtime)[-3:]}}
out['completed']={{d:len(list((root/d/'SimpleStreaming').glob('layer_*/DONE.json'))) for d in ['Logic','Factuality']}}
print(json.dumps(out))
''')

def launch():
    def one(slot):
        return r.python(slot,f'''import json,subprocess,os
from pathlib import Path
root=Path({REMOTE!r});gate=json.loads((root/'reports/MODEL_GATE.json').read_text());assert gate['status']=='PASS'
assert gate['worker_SHA256']==__import__('hashlib').sha256((root/'code/worker.py').read_bytes()).hexdigest()
assert gate['split_SHA256']=='61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac'
failed=root/'control/FAILED_{slot}.json'
if failed.exists():failed.rename(failed.with_name('FAILED_{slot}.input_slice_startup_archived.json'))
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(root/'code/controller.py'),'{slot}'],stdout=(root/'logs/controller.{slot}.log').open('a'),stderr=subprocess.STDOUT,env=env,start_new_session=True)
print(json.dumps(dict(controller_PID=p.pid,slot={slot})))
''',50)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(one,range(2))):print(i,v)

def fetch():
    code=f'''import tarfile,hashlib,json
from pathlib import Path
root=Path({REMOTE!r});dest=root/'returned_numeric_artifacts.tar.gz'
with tarfile.open(dest,'w:gz') as tar:
 for folder in ['code','reports','control','Logic','Factuality','logs']:
  for f in (root/folder).rglob('*'):
   if f.is_file() and f.suffix not in ['.lock','.pending'] and '__pycache__' not in f.parts:tar.add(f,arcname=str(f.relative_to(root)))
print(json.dumps(dict(path=str(dest),bytes=dest.stat().st_size,SHA256=hashlib.sha256(dest.read_bytes()).hexdigest())))
'''
    receipt=json.loads(r.python(0,code,300));state=r.STATE;archive=state/'returned_numeric_artifacts.tar.gz'
    # Fixed known path; binary stdout never reaches the conversation.
    cmd=r.command(0,'cat '+REMOTE+'/returned_numeric_artifacts.tar.gz')
    with archive.open('wb') as target:
        cp=subprocess.run(cmd,stdout=target,stderr=subprocess.PIPE,timeout=300)
    assert cp.returncode==0,cp.stderr.decode(errors='replace')[-500:]
    assert archive.stat().st_size==receipt['bytes'] and hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['SHA256']
    target=state/'returned';target.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as tar:
        for f in tar.getmembers():assert '..' not in Path(f.name).parts and not Path(f.name).is_absolute()
        tar.extractall(target)
    (state/'RETURN_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':globals()[sys.argv[1]]()
