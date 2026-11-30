"""Start a completed domain's single frozen TEST; never replay a started TEST."""
import sys,json
import operate as o
domain=sys.argv[1];slot=int(sys.argv[2]);assert domain=='Factuality'
code=f'''import subprocess,json,os,hashlib
from pathlib import Path
root=Path({o.REMOTE!r});out=root/{domain!r}/'SimpleStreaming'
assert len(list(out.glob('layer_*/DONE.json')))==64
if (out/'TEST_COMPLETE.json').exists():print(json.dumps({{'already_complete':True}}))
else:
 assert len(list((root/'Logic/SimpleStreaming').glob('layer_*/DONE.json')))<64,'Controller0 owns finalization when both domains are ready'
 assert not (out/'TEST_STARTED.json').exists(),'Do not replay a started TEST'
 free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());assert free>4500,free
 worker=root/'code/worker.py';assert hashlib.sha256(worker.read_bytes()).hexdigest()=='6378afccd30cab848393418caf37df50469c91d0b3304f93f24fa53b545485ea'
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 p=subprocess.Popen(['/opt/ss_venv/bin/python','-u',str(worker),'finalize',{domain!r}],stdout=(root/'logs'/({domain!r}+'.manual_frozen_TEST.log')).open('a'),stderr=subprocess.STDOUT,env=env,start_new_session=True)
 print(json.dumps({{'domain':{domain!r},'slot':{slot},'PID':p.pid,'GPU_free_MiB':free}}))
'''
receipt=json.loads(o.r.python(slot,code,35));(o.r.STATE/('FINALIZE_START.'+domain+'.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
