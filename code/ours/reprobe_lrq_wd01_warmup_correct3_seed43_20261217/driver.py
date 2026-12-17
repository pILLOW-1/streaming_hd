import subprocess,sys,os,shutil
from pathlib import Path
from events import verify
verify()
slot=sys.argv[1]
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
print('GPU',subprocess.getoutput('nvidia-smi --query-gpu=name,memory.free --format=csv,noheader'),shutil.disk_usage('/tmp').free,flush=True)
if slot=='0':
 subprocess.run([sys.executable,'source_cache.py',slot],check=True,env=env)
 jobs=[('Science','47')]
else:jobs=[[('Logic','48')],[('Factuality','47')]][int(slot)-1]
procs=[subprocess.Popen([sys.executable,'-u','train.py',*j],env=env) for j in jobs]
assert all(x==0 for x in [p.wait() for p in procs])
print('COMPLETE',flush=True)
