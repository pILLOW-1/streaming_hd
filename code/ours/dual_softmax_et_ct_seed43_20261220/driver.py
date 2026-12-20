import os,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from events import gate
gate()
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.free --format=csv,noheader; cat /sys/fs/cgroup/{memory.max,cpu.max}"),flush=True)
def run(d):
 if d=='Science':subprocess.run([sys.executable,'source_cache.py','0'],check=True)
 for j in ['fit','finish']:
  subprocess.run([sys.executable,'-u','train.py',d,j],check=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(run,['Science','Logic','Factuality']))
print('COMPLETE',flush=True)
