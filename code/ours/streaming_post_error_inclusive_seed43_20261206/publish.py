"""Normal scoped canonical Git publication, preserving all unrelated work."""
from pathlib import Path
import json,base64,zlib,sys,hashlib
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments'/S.name
sys.path.insert(0,str(W/'tmp/autodl_control'));import readout_cetus as remote
old_command=remote.command;remote.command=lambda cmd,host='hpc-login01.hpc.uts.edu.au':old_command(cmd,'hpc-login02.hpc.uts.edu.au')
index=json.loads((E/'result/index.json').read_text());assert index['completed']
(S/'SOURCE_FREEZE.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest()for p in S.glob('*.py')},indent=2)+'\n')
files={}
for p in S.iterdir():
 if p.suffix in['.py','.json']:files['code/ours/'+S.name+'/'+p.name]=p.read_text(encoding='utf-8')
for p in [E/'README.md',E/'config.json',*sorted((E/'result').rglob('*'))]:
 if p.is_file()and p.suffix in['.json','.md','.csv']:files['experiments/'+S.name+'/'+p.relative_to(E).as_posix()]=p.read_text(encoding='utf-8')
blob=base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
code=r'''import json,zlib,base64,subprocess,time,hashlib
from pathlib import Path
repo=Path('/shared/homes/u26487468/streaming_hd');files=json.loads(zlib.decompress(base64.b64decode(BLOB)));ident=IDENT
def git(*a,cwd=repo):return subprocess.check_output(['git',*a],cwd=cwd,text=True,stderr=subprocess.PIPE).strip()
def run(*a,cwd=repo):return subprocess.run(['git',*a],cwd=cwd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
run('fetch','origin','main');assert not git('diff','--cached','--name-only'),'Preserve staged work';ahead,behind=map(int,git('rev-list','--left-right','--count','HEAD...origin/main').split());assert ahead==0,'Preserve divergent canonical commits'
if behind:run('merge','--ff-only','origin/main')
changed=set(git('diff','--name-only').splitlines());assert not changed&set(files),'Preserve overlapping local edits'
parent=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/publication_worktrees');parent.mkdir(exist_ok=True,parents=True);work=parent/(ident+'_'+str(time.time_ns()));run('worktree','add','--detach',str(work),'origin/main')
for name,t in files.items():
 assert name.startswith(('experiments/'+ident+'/','code/ours/'+ident+'/'))and'..'not in Path(name).parts
 p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(t,encoding='utf-8')
run('add','--','experiments/'+ident,'code/ours/'+ident,cwd=work)
names=git('diff','--cached','--name-only',cwd=work).splitlines()
if names:
 run('commit','-m','Publish Qwen first-error-inclusive Streaming accepted results',cwd=work);commit=git('rev-parse','HEAD',cwd=work);run('push','origin','HEAD:main',cwd=work)
else:commit=git('rev-parse','HEAD',cwd=work)
run('fetch','origin','main');run('merge','--ff-only','origin/main');assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0]
for name,t in files.items():assert(repo/name).read_bytes()==t.encode(),name
freeze=json.loads((repo/'code/ours'/ident/'SOURCE_FREEZE.json').read_text())
for name,h in freeze.items():assert hashlib.sha256((repo/'code/ours'/ident/name).read_bytes()).hexdigest()==h
print(json.dumps(dict(status='PUBLISHED_CANONICAL_AND_REMOTE_VERIFIED',commit=commit,files=len(files),changed=len(names),time=time.time())))
'''.replace('IDENT',repr(S.name)).replace('BLOB',repr(blob))
v=json.loads(remote.python(code,timeout=90));(E/'runtime/PUBLICATION.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
