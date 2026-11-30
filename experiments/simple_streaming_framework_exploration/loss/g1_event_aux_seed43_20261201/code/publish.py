"""Publish only independently accepted g1 loss results via normal canonical Git."""
from pathlib import Path
import json,hashlib,tarfile,io,base64,sys,subprocess
root=Path(__file__).resolve().parent.parent
workspace=next(p for p in root.parents if(p/'MEMORY.md').exists())
sys.path.insert(0,str(workspace/'tmp/autodl_control'));import readout_cetus as c
assert json.loads((root/'result/index.json').read_text())['status']=='COMPLETE_INDEPENDENT_CPU_ACCEPTED'
freeze={p.relative_to(root/'code').as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in(root/'code').rglob('*')if p.is_file()and '__pycache__'not in p.parts and p.name not in ['SPLIT.json','SOURCE_FREEZE.json']}
(root/'code/SOURCE_FREEZE.json').write_text(json.dumps(freeze,indent=2)+'\n')
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz')as tar:
 for p in sorted(root.rglob('*')):
  if p.is_file()and(p.relative_to(root).parts[0]in ['code','result']or p.name in ['README.md','config.json'])and '__pycache__'not in p.parts and p.name!='SPLIT.json':
   assert p.suffix not in ['.pt','.npz','.npy'];tar.add(p,arcname=p.relative_to(root).as_posix())
(root/'runtime/PUBLISH_READY_NO_PRIVATE_DATA.tar.gz').write_bytes(buffer.getvalue())
if '--prepare-only' in sys.argv:
 print(json.dumps({'status':'PUBLISH_PAYLOAD_READY','bytes':len(buffer.getvalue()),'SHA256':hashlib.sha256(buffer.getvalue()).hexdigest()}));sys.exit(0)
script=r'''from pathlib import Path
import json,subprocess,base64,tarfile,io,hashlib,time
repo=Path('/shared/homes/u26487468/streaming_hd');rel='experiments/simple_streaming_framework_exploration/loss/g1_event_aux_seed43_20261201';leaf=repo/rel
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
assert git('branch','--show-current')=='main'
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,capture_output=True)
head=git('rev-parse','HEAD');origin=git('rev-parse','origin/main');actual=git('ls-remote','origin','refs/heads/main').split()[0]
assert head==origin==actual,'PUBLICATION_BLOCKED: preserve existing unpublished ancestor commits; do not bypass pending approval'
scope=[rel,'experiments/simple_streaming_framework_exploration/loss/README.md','experiments/simple_streaming_framework_exploration/loss/index.json']
assert not git('diff','--cached','--name-only'),'Preserve staged work'
assert not git('status','--porcelain','--',*scope),'Preserve overlapping edits'
main=(repo/'experiments/simple_streaming_framework_exploration/README.md').read_bytes()
leaf.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz')as tar:
 for p in tar.getmembers():assert not p.issym()and not p.islnk()and '..'not in Path(p.name).parts and not Path(p.name).is_absolute()and Path(p.name).name!='SPLIT.json'
 tar.extractall(leaf)
freeze=json.loads((leaf/'code/SOURCE_FREEZE.json').read_text());assert all(hashlib.sha256((leaf/'code'/p).read_bytes()).hexdigest()==h for p,h in freeze.items())
category=leaf.parent;p=category/'index.json';idx=json.loads(p.read_text())if p.exists()else{'entries':[]};entry={'id':leaf.name,'configuration':'Simple Streaming (g1 event supervision)','domains':['Logic','Factuality'],'status':'COMPLETE_INDEPENDENT_CPU_ACCEPTED','specification':leaf.name+'/README.md','result_index':leaf.name+'/result/index.json','TEST_model_replayed':False};idx['entries']=[x for x in idx['entries']if x['id']!=leaf.name]+[entry];p.write_text(json.dumps(idx,indent=2)+'\n')
p=category/'README.md'
if not p.exists():p.write_text('# Loss exploration\n\nControlled loss changes to Simple Streaming.\n\n'+(leaf/'README.md').read_text().split('## Step TEST AUROC (%)',1)[0].split('## Motivation',1)[0].split('\n',1)[-1]+'\n'+(leaf/'README.md').read_text()[(leaf/'README.md').read_text().index('## Step TEST AUROC (%)'):])
text=p.read_text();link='['+entry['configuration']+']('+leaf.name+'/README.md)'
if link not in text:p.write_text(text+'\n- '+link+' — Qwen Logic/Fact independently accepted.\n')
mirror=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd')
sources=[p for p in leaf.rglob('*')if p.is_file()]+[category/'README.md',category/'index.json']
for src in sources:
 dst=mirror/src.relative_to(repo)
 if dst.exists()and dst.read_bytes()!=src.read_bytes():
  old=subprocess.run(['git','show',head+':'+src.relative_to(repo).as_posix()],cwd=repo,capture_output=True);assert old.returncode==0 and dst.read_bytes()==old.stdout,'Preserve unique mirror edits'
for src in sources:
 dst=mirror/src.relative_to(repo);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
subprocess.run(['git','add','--',*scope],cwd=repo,check=True,capture_output=True)
files=git('diff','--cached','--name-only').splitlines();assert files and all(any(f==s or f.startswith(s+'/')for s in scope)for f in files)
assert not any(f.endswith(('.pt','.npz','.npy','SPLIT.json'))or '/runtime/'in f for f in files)
subprocess.run(['git','commit','-m','Report Qwen Logic Fact g1 event supervision results'],cwd=repo,check=True,capture_output=True)
subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,capture_output=True)
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,capture_output=True);subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,capture_output=True)
commit=git('rev-parse','HEAD');assert commit==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0]
assert main==(repo/'experiments/simple_streaming_framework_exploration/README.md').read_bytes()
print(json.dumps({'status':'PUBLISHED_NORMAL_CANONICAL_GIT','commit':commit,'HEAD':commit,'origin_main':commit,'actual_remote':commit,'main_fixed_only_unchanged':True,'public_hashes':{p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()for p in sources},'time':time.time()}))
'''.replace('PAYLOAD',repr(base64.b64encode(buffer.getvalue()).decode()))
proc=subprocess.run(c.command('/usr/bin/python3.12 -I -S -','hpc-login02.hpc.uts.edu.au'),input=script,text=True,encoding='utf-8',capture_output=True,timeout=240)
if proc.returncode:
 (root/'runtime/PUBLISH_READY.json').write_text(json.dumps({'status':'INDEPENDENT_CPU_ACCEPTED_PUBLICATION_BLOCKED','error':proc.stderr[-2000:]},indent=2)+'\n')
 raise RuntimeError(proc.stderr[-2000:])
receipt=json.loads(proc.stdout);(root/'runtime/PUBLICATION_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
