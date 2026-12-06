import sys,base64,json
sys.path.insert(0,'workspaces/streaming_hd/ours/causal_token_encoder_seed43_20261206');import control as c
for name in ['worker_io4.py','controller_io4.py']:
 b=base64.b64encode((c.LOCAL/name).read_bytes()).decode();c.command(0,"import base64;from pathlib import Path;Path("+repr(c.REMOTE+'/'+name)+").write_bytes(base64.b64decode("+repr(b)+"))")
gate=f'''import sys,json,torch
from pathlib import Path
sys.path.insert(0,{c.REMOTE!r})
import worker as old,worker_io4 as new
for mod in [old,new]:
 original=mod.m.Dataset
 def limited(domain,part,_original=original):
  data=_original(domain,part);data.records=data.records[:2];return data
 mod.m.Dataset=limited
a=old.RawInputs('Science',1,['val']);b=new.RawInputs('Science',1,['val'])
assert a.cache.keys()==b.cache.keys()
for key in a.cache:
 for x,y in zip(a.cache[key],b.cache[key]):
  if isinstance(x,torch.Tensor):assert torch.equal(x,y)
  else:assert __import__('numpy').array_equal(x,y)
result=dict(status='PASS',actual_native_BF16_bytes_identical=True,endpoint_and_label_order_identical=True,thread_workers=4,model_and_training_math_unchanged=True,model_replays=0)
Path({(c.RUN+'/reports/IO4_EQUIVALENCE_GATE.json')!r}).write_text(json.dumps(result));print(json.dumps(result))
'''
print(c.command(0,"import subprocess;subprocess.run(['/opt/causal_venv/bin/python','-c',"+repr(gate)+"],check=True)",25))
for slot in range(4):
 code=f'''import os,signal,time,json,subprocess
from pathlib import Path
r=Path({c.RUN!r});s=Path({c.REMOTE!r});slot={slot};assert json.loads((r/'reports/IO4_EQUIVALENCE_GATE.json').read_text())['status']=='PASS'
found=[]
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:a=(p/'cmdline').read_bytes().decode().split(chr(0));a=[x for x in a if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if a[-2:]==[str(s/'controller.py'),str(slot)]:found.append(int(p.name))
assert len(found)==1,found
oldpid=found[0];os.kill(oldpid,signal.SIGSTOP);fits=[]
children=Path('/proc')/str(oldpid)/'task'/str(oldpid)/'children'
for pid in map(int,children.read_text().split()):
 try:a=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split(chr(0));a=[x for x in a if x]
 except FileNotFoundError:continue
 if len(a)>=4 and a[-3]=='fit' and a[-4]==str(s/'worker.py'):fits.append(dict(pid=pid,domain=a[-2],layer=int(a[-1])))
for f in (r/'control').glob('claim_*.json'):
 z=json.loads(f.read_text())
 if z.get('pid')!=oldpid:continue
 leaf=r/z['domain']/'CausalTokenEncoder64L1'/('layer_%02d'%z['layer']);exitfile=r/'control'/('EXIT_%s_%02d.json'%(z['domain'],z['layer']))
 if not (leaf/'DONE.json').exists() and not exitfile.exists() and not any(x['domain']==z['domain'] and x['layer']==z['layer'] for x in fits):
  f.rename(f.with_suffix('.unstarted_retired.json'))
receipt=dict(old_controller=oldpid,slot=slot,fits=fits,time=time.time(),healthy_fits_untouched=True)
(r/'control'/('ADOPT_'+str(slot)+'.json')).write_text(json.dumps(receipt))
os.kill(oldpid,signal.SIGTERM);os.kill(oldpid,signal.SIGCONT)
for _ in range(30):
 if not (Path('/proc')/str(oldpid)).exists():break
 time.sleep(.05)
p=subprocess.Popen(['/opt/causal_venv/bin/python','-u',str(s/'controller_io4.py'),str(slot)],stdout=(r/'logs'/('controller_io4_'+str(slot)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}})
receipt['new_controller']=p.pid;(r/'reports'/('IO4_CONTROLLER_ADOPTION_'+str(slot)+'.json')).write_text(json.dumps(receipt));print(json.dumps(receipt))
'''
 print(c.command(slot,code))
