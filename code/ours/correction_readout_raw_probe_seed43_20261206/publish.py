"""Normal scoped Git publication of independently accepted diagnostic records."""
from pathlib import Path
import sys,json,base64,time
SOURCE=Path(__file__).resolve().parent;WS=next(p for p in SOURCE.parents if (p/'MEMORY.md').exists());IDENT=SOURCE.name;REL='experiments/simple_streaming_framework_exploration/readout/'+IDENT;EXP=WS/REL
sys.path.insert(0,str(WS/'tmp/autodl_control'));import readout_cetus as remote
records={p.stem:json.loads(p.read_text())for p in (EXP/'result').glob('*.json')if p.stem in ['Science','Logic','Factuality']}
assert records and all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' for v in records.values())
(SOURCE/'SOURCE_FREEZE.json').write_text(json.dumps({p.name:__import__('hashlib').sha256(p.read_text(encoding='utf-8').encode('utf-8')).hexdigest()for p in SOURCE.glob('*.py')},indent=2)+'\n')
payload={}
for p in SOURCE.iterdir():
 if p.suffix in ['.py','.json']:payload['code/ours/'+IDENT+'/'+p.name]=p.read_text(encoding='utf-8')
for p in [EXP/'README.md',EXP/'config.json',*sorted((EXP/'result').glob('*'))]:
 if p.is_file() and p.suffix in ['.json','.md']:payload[REL+'/'+p.relative_to(EXP).as_posix()]=p.read_text(encoding='utf-8')
blob=base64.b64encode(json.dumps(dict(files=payload,records=records)).encode()).decode()
code=r'''import base64,json,subprocess,time,hashlib
from pathlib import Path
b=json.loads(base64.b64decode(BLOB));ident=IDENT;rel=REL;repo=Path('/shared/homes/u26487468/streaming_hd')
def git(*a,cwd=repo):return subprocess.check_output(['git',*a],cwd=cwd,text=True,stderr=subprocess.PIPE).strip()
def run(*a,cwd=repo):return subprocess.run(['git',*a],cwd=cwd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
run('fetch','origin','main');assert not git('diff','--cached','--name-only'),'Preserve staged work'
ahead,behind=map(int,git('rev-list','--left-right','--count','HEAD...origin/main').split());assert ahead==0,'Preserve unpublished/divergent canonical commits'
if behind:run('merge','--ff-only','origin/main')
roots=['experiments/simple_streaming_framework_exploration/readout/index.json','experiments/simple_streaming_framework_exploration/index.json','experiments/simple_streaming_framework_exploration/readout/README.md']
changed=set(git('diff','--name-only').splitlines());assert not changed&set(roots) and not any(p.startswith(rel+'/') for p in changed),'Preserve overlapping canonical edits'
parent=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/publication_worktrees');parent.mkdir(parents=True,exist_ok=True);work=parent/(ident+'_'+str(time.time_ns()));run('worktree','add','--detach',str(work),'origin/main')
for name,text in b['files'].items():
 assert name.startswith((rel+'/','code/ours/'+ident+'/')) and '..' not in Path(name).parts
 p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(b['records'])==3 else 'PARTIAL_INDEPENDENTLY_ACCEPTED'
entry=dict(id=ident,kind='diagnostic',configuration='Raw SAPLMA endpoint and Streaming e/c correction probes',models=['Qwen3.8-27B'],domains=list(b['records']),requested_domains=['Logic','Factuality','Science'],status=status,result_index=ident+'/result/index.json',source='code/ours/'+ident,normalization='NONE',TEST_model_replayed=False)
for file,prefix in [(roots[0],''),(roots[1],'readout/')]:
 p=work/file;j=json.loads(p.read_text());items=j['entries'];v=dict(entry);v['result_index']=prefix+v['result_index'];matches=[i for i,a in enumerate(items)if a.get('id')==ident]
 if matches:assert len(matches)==1;items[matches[0]]=v
 else:items.append(v)
 p.write_text(json.dumps(j,indent=2)+'\n')
p=work/roots[2];s=p.read_text();line='| '+ident+' | Raw endpoint/Step/Prefix correction probes; no normalization | Qwen Logic, Fact, Science | '+status+' | [Results]('+ident+'/result/RESULTS.md) |'
old=[x for x in s.splitlines()if x.startswith('| '+ident+' |')]
if old:assert len(old)==1;s=s.replace(old[0],line)
else:
 end=s.find('\n## ');end=len(s)if end<0 else end;s=s[:end].rstrip()+'\n'+line+'\n'+s[end:]
p.write_text(s)
for d,v in b['records'].items():assert json.loads((work/rel/'result'/(d+'.json')).read_text())==v
run('add','--',rel,'code/ours/'+ident,*roots,cwd=work);files=git('diff','--cached','--name-only',cwd=work).splitlines();assert files
assert all(p.startswith((rel+'/','code/ours/'+ident+'/'))or p in roots for p in files)
assert not any(any(q in ['runtime','logs','checkpoints']for q in Path(p).parts)for p in files)
run('commit','-m','Publish Qwen '+', '.join(b['records'])+' raw SAPLMA and Streaming correction-probe diagnostics',cwd=work);commit=git('rev-parse','HEAD',cwd=work)
run('push','origin','HEAD:main',cwd=work);run('fetch','origin','main');run('merge','--ff-only','origin/main')
assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0]
for d,v in b['records'].items():assert json.loads((repo/rel/'result'/(d+'.json')).read_text())==v
print(json.dumps(dict(status='PUBLISHED_CANONICAL_AND_REMOTE_VERIFIED',commit=commit,domains=list(b['records']),files=files,time=time.time())))
'''.replace('BLOB',repr(blob)).replace('IDENT',repr(IDENT)).replace('REL',repr(REL))
value=json.loads(remote.python(code,timeout=90));(EXP/'runtime/PUBLICATION.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
