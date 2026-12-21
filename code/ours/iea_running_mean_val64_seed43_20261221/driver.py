import sys,os,subprocess,time
from pathlib import Path
slot=sys.argv[1]
dom,i={'0':('Logic','48'),'1':('Science','47'),'2':('Factuality','47')}[slot]
r=Path('/workspace/qwen_relation/results')/Path.cwd().name/dom
r.mkdir(exist_ok=True)
(r/i).mkdir(exist_ok=False)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
if dom=='Science':subprocess.run([sys.executable,'source_cache.py',slot],check=True,env=env)
for arg in (i,'test'):
 subprocess.run([sys.executable,'-u','train.py',dom,arg],check=True,env=env)
print('COMPLETE')
