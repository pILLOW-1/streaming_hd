from pathlib import Path
import sys,json,subprocess,hashlib,tarfile,concurrent.futures
r=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(r/'code'));import runpod_control as c
assert not(r/'runtime/FACT_CANDIDATE_RETURN_RECEIPT.json').exists(),'Inspect existing verified pre-return instead of duplicating it'
script=r'''from pathlib import Path
import json,tarfile,hashlib
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;paths=[]
for d in ['Factuality']:
 for l in range(1,65):
  for arm in ['HaMIStepPreviousState']:
   leaf=root/d/arm/f'layer_{l:02d}'
   if(l-1)%4!=slot or not(leaf/'DONE.json').exists():continue
   paths.extend(p for p in leaf.iterdir()if p.is_file()and p.suffix not in ['.lock','.pending'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
out=Path('/tmp/hami_step_previous_state_seed43_20261202/transport')/f'fact_candidate_return_part_{slot}.tar.gz';out.parent.mkdir(parents=True,exist_ok=True);files={}
with tarfile.open(out,'w:gz',compresslevel=1)as tar:
 for p in paths:
  name=p.relative_to(root).as_posix();files[name]=dict(bytes=p.stat().st_size,SHA256=sha(p));tar.add(p,arcname=name)
print(json.dumps(dict(slot=slot,path=str(out),bytes=out.stat().st_size,SHA256=sha(out),files=files)))
'''
def part(i):
 v=json.loads(c.python(i,script.replace('SLOT',str(i)),240));(c.STATE/f'FACT_CANDIDATE_RETURN_PART_{i}.json').write_text(json.dumps(v,indent=2)+'\n');dest=c.STATE/f'fact_candidate_return_part_{i}.tar.gz'
 with dest.open('wb')as f:p=subprocess.run(c.command(i,'cat '+v['path']),stdout=f,stderr=subprocess.PIPE,timeout=900)
 assert p.returncode==0 and dest.stat().st_size==v['bytes']and hashlib.sha256(dest.read_bytes()).hexdigest()==v['SHA256']
 ret=c.STATE/'returned';ret.mkdir(exist_ok=True)
 with tarfile.open(dest,'r:gz')as tar:
  assert {x.name for x in tar.getmembers()}==set(v['files'])
  for x in tar.getmembers():assert x.isfile()and not Path(x.name).is_absolute()and'..'not in Path(x.name).parts and not x.issym()and not x.islnk()
  for member in tar.getmembers():
   existing=ret/member.name
   if existing.exists():assert existing.stat().st_size==v['files'][member.name]['bytes']and hashlib.sha256(existing.read_bytes()).hexdigest()==v['files'][member.name]['SHA256']
  tar.extractall(ret)
 for name,pin in v['files'].items():
  p=ret/name;assert p.stat().st_size==pin['bytes']and hashlib.sha256(p.read_bytes()).hexdigest()==pin['SHA256']
 print(json.dumps(dict(slot=i,verified_bytes=v['bytes'],files=len(v['files']))),flush=True);return v
with concurrent.futures.ThreadPoolExecutor(4)as pool:parts=list(pool.map(part,range(4)))
(c.STATE/'FACT_CANDIDATE_RETURN_RECEIPT.json').write_text(json.dumps(dict(status='COMPLETED_CANDIDATES_ONLY_PRIVATE_PRE_RETURN_VERIFIED',parts=[{k:v for k,v in x.items()if k!='files'}for x in parts],files=sum(len(x['files'])for x in parts),total_bytes=sum(x['bytes']for x in parts)),indent=2)+'\n');print('Completed immutable candidate pre-return; all cards remain training.')
