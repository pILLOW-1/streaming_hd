from pathlib import Path
import os,sys,subprocess,time,json,fcntl
slot=sys.argv[1];root=Path('/workspace/qwen_relation/results')/Path.cwd().name;dr=root/'Science'/'Step'
deadline=json.loads((root/'BUDGET.json').read_text())['deadline']
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def free():
 p=Path('/sys/fs/cgroup')
 if (p/'memory.max').exists():
  return int((p/'memory.max').read_text())-int((p/'memory.stat').read_text().split('anon ')[1].split()[0])
 p=p/'memory'
 return int((p/'memory.limit_in_bytes').read_text())-int((p/'memory.stat').read_text().split('rss ')[1].split()[0])
extra=[]
for j in range(2):
 if free()<25e9 or time.time()>deadline-400 or len(list(dr.glob('claim*')))>=64:break
 tag=slot+'_boost'+str(j)
 print(tag,free(),flush=True)
 extra.append(subprocess.Popen([sys.executable,'-u','train.py','Science',tag,'Step'],env=env))
 time.sleep(7)
for proc in extra:print('done',proc.pid,proc.wait(),flush=True)
