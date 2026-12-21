import subprocess,sys,os,shutil
from pathlib import Path
from events import verify
verify()
slot=sys.argv[1]
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
print('GPU',subprocess.getoutput('nvidia-smi --query-gpu=name,memory.free --format=csv,noheader'),shutil.disk_usage('/tmp').free,flush=True)
if slot=='0':
 subprocess.run([sys.executable,'source_cache.py',slot],check=True,env=env)
 jobs=[('Science','49')]
else:jobs=[[('Logic','47')],[('Factuality','48')]][int(slot)-1]
procs=[subprocess.Popen([sys.executable,'-u','train.py',*j],env=env) for j in jobs]
codes=[p.wait() for p in procs]
for domain,layer in jobs:
    local=Path('/tmp')/Path.cwd().name/domain
    if not (local/'tested.json').exists():
        volume=Path('/workspace/qwen_relation/results')/Path.cwd().name/'interrupted'/domain
        shutil.copytree(local,volume,dirs_exist_ok=True)
        print('INCOMPLETE: preserved local progress',domain,flush=True)
        sys.exit(2)
assert all(x==0 for x in codes)
print('COMPLETE',flush=True)
