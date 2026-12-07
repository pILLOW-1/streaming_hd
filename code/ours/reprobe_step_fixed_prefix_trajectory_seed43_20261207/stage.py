import control as c
import io,tarfile,base64,json,time
def stage():
 b=io.BytesIO()
 with tarfile.open(fileobj=b,mode='w:gz')as a:
  for p in c.LOCAL.iterdir():
   if p.suffix in ['.py','.json']:a.add(p,arcname=p.name)
 blob=base64.b64encode(b.getvalue()).decode()
 code=f'''from pathlib import Path
import tarfile,io,base64,hashlib,json
s=Path({c.REMOTE!r});r=Path({c.RUN!r});assert not s.exists()and not r.exists();s.mkdir(parents=True);r.mkdir(parents=True)
for n in ['logs','reports','control']:(r/n).mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})),mode='r:gz')as a:
 assert all(x.isfile()and'/'not in x.name and'..'not in x.name for x in a.getmembers());a.extractall(s)
p=Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206/SPLIT.json');b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124';(s/'SPLIT.json').write_bytes(b)
(r/'BUDGET.json').write_text({(c.STATE/'BUDGET.json').read_text()!r});print(json.dumps(dict(split_SHA256=hashlib.sha256(b).hexdigest())))'''
 print(c.command(0,code),flush=True)
def boot(slot):
 cmd=f'python3 -m venv --system-site-packages /opt/reprobe_venv && /opt/reprobe_venv/bin/pip install scikit-learn==1.7.2 && /opt/reprobe_venv/bin/python {c.REMOTE}/source_cache.py {slot} && /opt/reprobe_venv/bin/python {c.REMOTE}/worker.py gate'
 if slot==0:cmd+=f' && /opt/reprobe_venv/bin/python {c.REMOTE}/worker.py profile'
 cmd+=f' && /opt/reprobe_venv/bin/python -u {c.REMOTE}/controller.py {slot}'
 code=f"import subprocess,os,json;from pathlib import Path;p=subprocess.Popen(['bash','-lc',{cmd!r}],stdin=subprocess.DEVNULL,stdout=Path({c.RUN!r}+'/logs/controller_{slot}.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}});print(json.dumps(dict(slot={slot},pid=p.pid)))"
 print(c.command(slot,code),flush=True);c.write(c.STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=c.pod(slot)))
if __name__=='__main__':
 import sys
 if sys.argv[1]=='stage':stage()
 else:boot(int(sys.argv[1]))
