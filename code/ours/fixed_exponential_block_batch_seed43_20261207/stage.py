"""Stage one frozen experiment, then launch four bounded disjoint controllers."""
import control as c
import io,tarfile,base64,json,concurrent.futures,time

def main():
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz')as archive:
  for f in c.LOCAL.iterdir():
   if f.suffix in ['.py','.json']:archive.add(f,arcname=f.name)
 blob=base64.b64encode(buf.getvalue()).decode()
 code=f'''import os,json,subprocess,tarfile,io,base64,hashlib
from pathlib import Path
s=Path({c.REMOTE!r});r=Path({c.RUN!r});assert not s.exists()and not r.exists()
s.mkdir(parents=True);r.mkdir(parents=True)
for name in ['reports','control','logs']:(r/name).mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})),mode='r:gz')as t:
 assert all(x.isfile()and'/'not in x.name and'..'not in x.name for x in t.getmembers());t.extractall(s)
p=Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206/SPLIT.json');raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124';(s/'SPLIT.json').write_bytes(raw)
(r/'BUDGET.json').write_text({(c.STATE/'BUDGET.json').read_text()!r})
print(json.dumps(dict(source=str(s),split_SHA256=hashlib.sha256(raw).hexdigest())))
'''
 print(c.command(0,code),flush=True)
 def boot(slot):
  cmd=f'python3 -m venv --system-site-packages /opt/block_venv && /opt/block_venv/bin/pip install scikit-learn==1.7.2 && /opt/block_venv/bin/python -u {c.REMOTE}/worker.py gate && /opt/block_venv/bin/python -u {c.REMOTE}/controller.py {slot}'
  code=f"import os,subprocess,json;from pathlib import Path;p=subprocess.Popen(['bash','-lc',{cmd!r}],stdin=subprocess.DEVNULL,stdout=Path({c.RUN!r}+'/logs/controller_{slot}.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}});print(json.dumps(dict(slot={slot},pid=p.pid)))"
  value=c.command(slot,code);c.write(c.STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=c.pod(slot)));return value
 with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:
  for value in pool.map(boot,range(4)):print(value,flush=True)

if __name__=='__main__':main()
