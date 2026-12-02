from pathlib import Path
import sys,json,subprocess,hashlib,tarfile,concurrent.futures,time
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
remote='/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202'
script=r'''from pathlib import Path
import json,hashlib,tarfile,re
root=Path(REMOTE);slot=SLOT;previous=PREVIOUS
assert(root/'control/COMPLETE_0.json').exists()
for d in ['Logic','Factuality']:
 for arm in ['HaMIStepPreviousState']:
  assert(root/d/arm/'TEST_COMPLETE.json').exists()
  assert len(list((root/d/arm).glob('layer_*/DONE.json')))==64
paths=[]
for folder in ['code','reports','control','Logic','Factuality','logs']:
 for p in(root/folder).rglob('*'):
  if not p.is_file()or p.suffix in ['.lock','.pending']or '__pycache__'in p.parts:continue
  name=p.relative_to(root).as_posix();m=re.search(r'/layer_(\d+)/',name);owner=(int(m[1])-1)%4 if m else 0
  if owner==slot:paths.append(p)
manifest={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
transport=Path('/tmp/hami_step_previous_state_seed43_20261202/transport');transport.mkdir(parents=True,exist_ok=True);archive=transport/('return_part_'+str(slot)+'.tar.gz');retained={}
with tarfile.open(archive,'w:gz',compresslevel=1)as tar:
 for p in paths:
  name=p.relative_to(root).as_posix();pin={'bytes':p.stat().st_size,'SHA256':sha(p)}
  if name in previous:
   assert pin==previous[name],('Completed candidate changed',name);retained[name]=pin;continue
  manifest[name]=pin;tar.add(p,arcname=name)
assert set(retained)==set(previous)
print(json.dumps(dict(slot=slot,path=str(archive),bytes=archive.stat().st_size,SHA256=sha(archive),files=manifest,retained_previous=retained)))
'''.replace('REMOTE',repr(remote))
def part(slot):
 closed={x['slot']for x in json.loads((r.STATE/'PRE_CLOSED_PODS.json').read_text())}if(r.STATE/'PRE_CLOSED_PODS.json').exists()else set();access_slot=0 if slot in closed else slot
 prior={}
 for prefix in ['PRE_RETURN_PART','FACT_CANDIDATE_RETURN_PART','LATE_PRE_RETURN_PART']:
  path=r.STATE/f'{prefix}_{slot}.json'
  if path.exists():
   for name,pin in json.loads(path.read_text())['files'].items():
    assert name not in prior or prior[name]==pin,('Immutable prior candidate changed',name)
    prior[name]=pin
 for path in r.STATE.glob('PRE_CLOSE_PART_*.json'):
  for name,pin in json.loads(path.read_text())['files'].items():
   import re
   match=re.search(r'/layer_(\d+)/',name)
   if match and(int(match[1])-1)%4==slot:
    assert name not in prior or prior[name]==pin,('Immutable preclosed-card candidate changed',name)
    prior[name]=pin
 v=json.loads(r.python(access_slot,script.replace('SLOT',str(slot)).replace('PREVIOUS',repr(prior)),240));(r.STATE/f'RETURN_PART_{slot}.json').write_text(json.dumps(v,indent=2)+'\n');dest=r.STATE/f'return_part_{slot}.tar.gz'
 with dest.open('wb')as f:p=subprocess.run(r.command(access_slot,'cat '+v['path']),stdout=f,stderr=subprocess.PIPE,timeout=900)
 assert p.returncode==0 and dest.stat().st_size==v['bytes']and hashlib.sha256(dest.read_bytes()).hexdigest()==v['SHA256']
 returned=r.STATE/'returned';returned.mkdir(exist_ok=True)
 with tarfile.open(dest,'r:gz')as tar:
  members=tar.getmembers();assert {x.name for x in members}==set(v['files'])
  for x in members:assert not Path(x.name).is_absolute()and'..'not in Path(x.name).parts and x.isfile()and not x.issym()and not x.islnk()
  tar.extractall(returned)
 for name,pin in {**v['files'],**v['retained_previous']}.items():
  p=returned/name;assert p.stat().st_size==pin['bytes']and hashlib.sha256(p.read_bytes()).hexdigest()==pin['SHA256']
 print(json.dumps({'slot':slot,'archive_bytes':v['bytes'],'verified_files':len(v['files'])}),flush=True);return v
with concurrent.futures.ThreadPoolExecutor(4)as pool:parts=list(pool.map(part,range(4)))
seen=set()
for v in parts:
 names=set(v['files'])|set(v['retained_previous']);assert not seen.intersection(names);seen.update(names)
assert all(f'{d}/{arm}/layer_{l:02d}/resume.pt'in seen for d in ['Logic','Factuality']for arm in ['HaMIStepPreviousState']for l in range(1,65))
previous_receipts=[json.loads((r.STATE/name).read_text())for name in ['PRE_RETURN_RECEIPT.json','FACT_CANDIDATE_RETURN_RECEIPT.json','LATE_PRE_RETURN_RECEIPT.json']if(r.STATE/name).exists()]
preclosed_parts=[json.loads(p.read_text())for p in r.STATE.glob('PRE_CLOSE_PART_*.json')]
if preclosed_parts:previous_receipts.append(dict(status='PRECLOSED_IDLE_CARD_DELTAS',parts=[{k:v for k,v in x.items()if k not in ['files','already_local']}for x in preclosed_parts],total_bytes=sum(x['bytes']for x in preclosed_parts)))
pre=dict(status='ALL_PRIOR_IMMUTABLE_RETURN_RECEIPTS',receipts=previous_receipts,total_bytes=sum(x['total_bytes']for x in previous_receipts))if previous_receipts else None
(r.STATE/'RETURN_RECEIPT.json').write_text(json.dumps(dict(status='TWO_PHASE_DISJOINT_FULL_PRIVATE_ARCHIVES_BYTES_HASH_AND_FILE_COVERAGE_VERIFIED',parts=[{k:v for k,v in p.items()if k not in ['files','retained_previous']}for p in parts],pre_return_receipt=pre,files=len(seen),total_bytes=sum(v['bytes']for v in parts)+(pre['total_bytes']if pre else 0)),indent=2)+'\n')
proof=r'''from pathlib import Path
import json
root=Path(REMOTE);active=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if any(str(root/'code'/n).encode()in p.read_bytes().split(bytes([0]))for n in ['worker.py','worker_v2.py','worker_host.py','worker_cont.py']):active.append(p.parent.name)
 except(FileNotFoundError,PermissionError,ProcessLookupError):pass
assert not active,active;print(json.dumps({'active':active}))
'''.replace('REMOTE',repr(remote))
closed=json.loads((r.STATE/'PRE_CLOSED_PODS.json').read_text())if(r.STATE/'PRE_CLOSED_PODS.json').exists()else [];live=[i for i in range(4)if i not in {x['slot']for x in closed}]
for i in live:assert json.loads(r.python(i,proof,25))['active']==[]
for i in live:r.api.call(['pod','stop',r.pod(i)]);assert r.api.call(['pod','get',r.pod(i)])['desiredStatus']=='EXITED'
for i in live:r.api.call(['pod','delete',r.pod(i)])
ids=[r.pod(i)for i in range(4)];pods=r.api.safe_pods(r.api.call(['pod','list']));volumes=r.api.call(['network-volume','list']);assert not any(p['id']in ids for p in pods);assert any(v['id']=='fcsu28qkr3'and v['size']==1000 for v in volumes)
v=dict(status='ALL_OWNED_PODS_TERMINATED_AFTER_REQUIRED_ARTIFACT_RETURN',pods=ids,early_closed_idle_cards=closed,actual_pod_list=pods,original_volume_verified=volumes,time=time.time());(r.STATE/'TEARDOWN_VERIFIED.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
