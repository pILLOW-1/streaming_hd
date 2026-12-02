from pathlib import Path
import sys,json,hashlib,base64,subprocess,tarfile,time
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
slot=int(sys.argv[1]);assert slot in [1,2,3]
closed_path=r.STATE/'PRE_CLOSED_PODS.json';closed=json.loads(closed_path.read_text())if closed_path.exists()else[];assert slot not in [x['slot']for x in closed]
local={}
for name in ['PRE_RETURN_PART','FACT_CANDIDATE_RETURN_PART','LATE_PRE_RETURN_PART']:
 for p in r.STATE.glob(name+'_*.json'):
  for n,pin in json.loads(p.read_text())['files'].items():
   q=r.STATE/'returned'/n
   if q.exists()and q.stat().st_size==pin['bytes']and hashlib.sha256(q.read_bytes()).hexdigest()==pin['SHA256']:local[n]=pin
script='''from pathlib import Path
import json,re,hashlib,tarfile,os
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;known=KNOWN
live=json.loads((root/'control'/f'LIVE_{slot}.json').read_text());assert not live['active'];active=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=p.read_bytes().split(bytes([0]))
  if any(str(root/'code'/n).encode()in args for n in ['worker.py','worker_v2.py','worker_host.py']):active.append(p.parent.name)
 except(FileNotFoundError,ProcessLookupError):pass
assert not active,active
paths=[]
for log in(root/'logs').glob(f'*.slot{slot}.log'):
 m=re.fullmatch(r'(Logic|Factuality)\.L(\d+)\.slot\d+\.log',log.name)
 if not m:continue
 leaf=root/m[1]/'HaMIStepPreviousState'/f'layer_{int(m[2]):02d}';assert(leaf/'DONE.json').exists(),str(leaf)
 for p in leaf.iterdir():
  if p.is_file()and p.suffix not in ['.lock','.pending']:paths.append(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
files={};verified={};archive=Path('/tmp/hami_step_previous_state_seed43_20261202/transport')/f'preclose_{slot}.tar.gz';archive.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(archive,'w:gz',compresslevel=1)as tar:
 for p in paths:
  name=p.relative_to(root).as_posix();pin=dict(bytes=p.stat().st_size,SHA256=sha(p))
  if name in known:assert known[name]==pin;verified[name]=pin
  elif name not in files:files[name]=pin;tar.add(p,arcname=name)
print(json.dumps(dict(slot=slot,archive=str(archive),bytes=archive.stat().st_size,SHA256=sha(archive),files=files,already_local=verified,active_fit_PIDs=[])))
'''.replace('SLOT',str(slot)).replace('KNOWN',repr(local))
v=json.loads(r.python(slot,script,90));dest=r.STATE/f'preclose_{slot}.tar.gz'
with dest.open('wb')as f:p=subprocess.run(r.command(slot,'cat '+v['archive']),stdout=f,stderr=subprocess.PIPE,timeout=180)
assert p.returncode==0 and dest.stat().st_size==v['bytes']and hashlib.sha256(dest.read_bytes()).hexdigest()==v['SHA256']
with tarfile.open(dest)as tar:
 assert {x.name for x in tar.getmembers()}==set(v['files'])
 for x in tar.getmembers():assert x.isfile()and not x.issym()and not x.islnk()and'..'not in Path(x.name).parts
 tar.extractall(r.STATE/'returned')
for n,pin in {**v['files'],**v['already_local']}.items():
 p=r.STATE/'returned'/n;assert p.stat().st_size==pin['bytes']and hashlib.sha256(p.read_bytes()).hexdigest()==pin['SHA256']
(r.STATE/f'PRE_CLOSE_PART_{slot}.json').write_text(json.dumps(v,indent=2)+'\n')
r.api.call(['pod','stop',r.pod(slot)]);assert r.api.call(['pod','get',r.pod(slot)])['desiredStatus']=='EXITED';r.api.call(['pod','delete',r.pod(slot)]);assert not any(x['id']==r.pod(slot)for x in r.api.safe_pods(r.api.call(['pod','list'])))
closed.append(dict(slot=slot,pod=r.pod(slot),time=time.time(),status='IDLE_CARD_TERMINATED_AFTER_OWN_CANDIDATES_FULLY_BACKED_UP',new_archive_bytes=v['bytes'],network_volume_retained='fcsu28qkr3'));closed_path.write_text(json.dumps(closed,indent=2)+'\n');print(json.dumps(closed[-1]))
