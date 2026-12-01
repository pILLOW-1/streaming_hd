import sys,json,base64,tarfile,io,concurrent.futures,hashlib
from pathlib import Path
import runpod_control as r
HERE=Path(__file__).resolve().parent;REMOTE='/workspace/qwen_relation/results/shared_adapter_dual_query_seed43_20261201'
def slots():return sorted(int(p.stem.split('_')[-1])for p in r.STATE.glob('BOOT_[0-9].json'))
def stage(slot):
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz')as tar:
        for name in ['worker.py','reader.py','controller.py','SPLIT.json','accept_saved.py','a2_original/pooling.py']:tar.add(HERE/name,arcname='code/'+name)
    blob=base64.b64encode(buffer.getvalue()).decode()
    script=f'''from pathlib import Path
import json,base64,tarfile,io,os,subprocess
root=Path({REMOTE!r});root.mkdir(exist_ok=True)
for name in ['logs','control','reports']:(root/name).mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})),mode='r:gz')as t:
 for f in t.getmembers():assert f.name.startswith('code/')and'..'not in f.name
 t.extractall(root)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd='python3 -m venv --system-site-packages /opt/ss_venv && /opt/ss_venv/bin/pip install scikit-learn==1.7.2 > /tmp/rejudge_install.log 2>&1 && /opt/ss_venv/bin/python -u '+str(root/'code/worker.py')+' gate'
p=subprocess.Popen(['bash','-lc',cmd],env=env,stdout=(root/'logs'/('gate.{slot}.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({{'setup_PID':p.pid,'slot':{slot}}}))
'''
    print(slot,r.python(slot,script,40))
def launch(slot):
    script=f'''from pathlib import Path
import json,os,subprocess,hashlib
root=Path({REMOTE!r});g=json.loads((root/'reports/MODEL_GATE.json').read_text());assert g['status']=='PASS'
assert g['worker_SHA256']==hashlib.sha256((root/'code/worker.py').read_bytes()).hexdigest()
assert g['reader_SHA256']==hashlib.sha256((root/'code/reader.py').read_bytes()).hexdigest()
assert g['split_SHA256']=='61a2bb4ed3a95435f96b555c2fa894b6c245cbcfb978f0b32db248610f8736ac'
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(root/'code/controller.py'),'{slot}'],env=env,stdout=(root/'logs/controller.{slot}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
(root/'control/LAUNCH_{slot}.json').write_text(json.dumps({{'PID':p.pid,'slot':{slot},'worker_SHA256':g['worker_SHA256'],'reader_SHA256':g['reader_SHA256']}}))
print(json.dumps({{'controller_PID':p.pid,'slot':{slot}}}))
'''
    print(slot,r.python(slot,script,30))
def check(slot):
    script=f'''from pathlib import Path
import json,subprocess,time
root=Path({REMOTE!r});out={{'slot':{slot},'time':time.time()}}
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()
out['counts']={{d:{{a:len(list((root/d/a).glob('layer_*/DONE.json')))for a in ['SharedAdapterFixedQueries','SharedAdapterDualQueries']}}for d in ['Logic','Factuality']}}
out['TEST']={{d:{{a:(root/d/a/'TEST_COMPLETE.json').exists()for a in ['SharedAdapterFixedQueries','SharedAdapterDualQueries']}}for d in ['Logic','Factuality']}}
p=root/'control/LIVE_{slot}.json';out['live']=json.loads(p.read_text())if p.exists()else None
out['failures']={{p.name:json.loads(p.read_text())for p in(root/'control').glob('FAILED_*.json')}}
out['gate']=json.loads((root/'reports/MODEL_GATE.json').read_text())if(root/'reports/MODEL_GATE.json').exists()else None
out['logs']={{p.name:p.read_text()[-1800:]for p in sorted((root/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)[-3:]}}
print(json.dumps(out))
'''
    value=json.loads(r.python(slot,script,35));(r.STATE/f'LATEST_{slot}.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
if __name__=='__main__':
    action=sys.argv[1];chosen=list(map(int,sys.argv[2:]))or slots()
    with concurrent.futures.ThreadPoolExecutor(len(chosen))as ex:
        for future in [ex.submit(globals()[action],slot)for slot in chosen]:future.result()
