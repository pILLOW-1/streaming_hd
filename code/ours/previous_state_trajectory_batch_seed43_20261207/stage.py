import control as c
import io,tarfile,base64,json,time,concurrent.futures

def main():
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz')as a:
  for p in c.LOCAL.iterdir():
   if p.suffix in ['.py','.json']:a.add(p,arcname=p.name)
 blob=base64.b64encode(buf.getvalue()).decode()
 code=f'''from pathlib import Path
import json,tarfile,io,base64,hashlib
s=Path({c.REMOTE!r});r=Path({c.RUN!r});assert not s.exists()and not r.exists();s.mkdir(parents=True);r.mkdir(parents=True)
for n in ['reports','control','logs']:(r/n).mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})),mode='r:gz')as a:
 assert all(x.isfile()and'/'not in x.name and'..'not in x.name for x in a.getmembers());a.extractall(s)
p=Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206/SPLIT.json');b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124';(s/'SPLIT.json').write_bytes(b)
(r/'BUDGET.json').write_text({(c.STATE/'BUDGET.json').read_text()!r})
plan=json.loads(b);print(json.dumps(dict(split_SHA256=hashlib.sha256(b).hexdigest(),counts={{d:dict(all=sum(len(x['all_spans'])for x in plan['domains'][d]['records']),retained=sum(len(x['retained_original_step_ids'])for x in plan['domains'][d]['records']))for d in ['Logic','Factuality','Science']}})))'''
 print(c.command(0,code),flush=True)
def boot(slot):
 cmd=f'python3 -m venv --system-site-packages /opt/block_venv && /opt/block_venv/bin/pip install scikit-learn==1.7.2 && /opt/block_venv/bin/python {c.REMOTE}/source_cache.py {slot} && /opt/block_venv/bin/python {c.REMOTE}/worker.py gate && /opt/block_venv/bin/python -u {c.REMOTE}/controller.py {slot}'
 code=f"import os,subprocess,json;from pathlib import Path;p=subprocess.Popen(['bash','-lc',{cmd!r}],stdin=subprocess.DEVNULL,stdout=Path({c.RUN!r}+'/logs/controller_{slot}.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}});print(json.dumps(dict(slot={slot},pid=p.pid)))"
 value=c.command(slot,code);c.write(c.STATE/f'STAGED_{slot}.json',dict(time=time.time(),id=c.pod(slot)));print(value,flush=True)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='stage':main()
 else:boot(int(sys.argv[1]))
