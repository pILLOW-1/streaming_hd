"""Normal scoped publication; preserve canonical work and verify safe fast-forward."""
from pathlib import Path
import sys,json,base64,zlib,hashlib
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments/simple_streaming_framework_exploration/readout'/S.name
sys.path.insert(0,str(W/'tmp/autodl_control'));import readout_cetus as remote
old=remote.command;remote.command=lambda cmd,host='hpc-login01.hpc.uts.edu.au':old(cmd,'hpc-login02.hpc.uts.edu.au')
cells={p.stem:json.loads(p.read_text())for p in(E/'result').glob('*.json')if'.ReProbeStepFixedPrefixTrajectory'in p.stem};assert cells
assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'for v in cells.values())
(S/'SOURCE_FREEZE.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest()for p in S.glob('*.py')},indent=2)+'\n')
rel='experiments/simple_streaming_framework_exploration/readout/'+S.name;files={}
for p in S.iterdir():
 if p.suffix in ['.py','.json']:files['code/ours/'+S.name+'/'+p.name]=p.read_text(encoding='utf-8')
for p in [E/'README.md',E/'config.json',*sorted((E/'result').glob('*'))]:
 if p.is_file()and p.suffix in ['.json','.md','.csv']:files[rel+'/'+p.relative_to(E).as_posix()]=p.read_text(encoding='utf-8')
blob=base64.b64encode(zlib.compress(json.dumps(dict(files=files,cells=cells)).encode())).decode()
code=r'''
from pathlib import Path
import subprocess,json,zlib,base64,time,hashlib
repo=Path('/shared/homes/u26487468/streaming_hd');bundle=json.loads(zlib.decompress(base64.b64decode(__BLOB__)));ident=__IDENT__;rel=__REL__;summary='experiments/simple_streaming_framework_exploration/readout/README.md'
def git(*a,cwd=repo):return subprocess.check_output(['git',*a],cwd=cwd,text=True,stderr=subprocess.PIPE).strip()
def run(*a,cwd=repo):subprocess.run(['git',*a],cwd=cwd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
run('fetch','origin','main');assert not git('diff','--cached','--name-only'),'Preserve staged work';ahead,behind=map(int,git('rev-list','--left-right','--count','HEAD...origin/main').split());assert ahead==0,'Preserve divergent commits'
dirty=set(git('diff','--name-only').splitlines())|set(git('ls-files','--others','--exclude-standard').splitlines());assert not dirty&(set(bundle['files'])|{summary}),'Preserve overlapping canonical edits'
if behind:run('merge','--ff-only','origin/main')
work=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/publication_worktrees')/(ident+'_'+str(time.time_ns()));run('worktree','add','--detach',str(work),'origin/main')
for name,text in bundle['files'].items():
 assert name.startswith((rel+'/','code/ours/'+ident+'/'))and'..'not in Path(name).parts
 p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
p=work/summary;text=p.read_text();lines=text.splitlines();level=None;columns=None;found=set()
names={'ReProbeStepFixedPrefixTrajectory':'Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch)'}
for i,line in enumerate(lines):
 if line.startswith('## Step TEST'):level='step';columns=None
 elif line.startswith('## Prefix TEST'):level='prefix';columns=None
 elif line.startswith('## '):level=None;columns=None
 if level and line.startswith('| Configuration |'):columns=[x.strip()for x in line.strip('|').split('|')]
 if not level or not columns:continue
 for arm,name in names.items():
  if line.startswith('|')and line.strip('|').split('|')[0].strip()==name:
   row=[x.strip()for x in line.strip('|').split('|')]
   for domain in ['Logic','Factuality','Science']:
    v=bundle['cells'].get(domain+'.'+arm)
    if v:row[columns.index('Fact'if domain=='Factuality'else domain)]=f"{v['metrics'][level]['AUROC']*100:.2f}"
   lines[i]='| '+' | '.join(row)+' |';found.add((level,arm))
text='\n'.join(lines)+'\n'
for level,title in [('step','Step'),('prefix','Prefix')]:
 for arm,name in names.items():
  if(level,arm)in found:continue
  heading='## '+title+' TEST';begin=text.index(heading);end=text.find('\n## ',begin+len(heading));end=len(text)if end<0 else end;part=text[begin:end];rows=part.splitlines();header=next(x for x in rows if x.startswith('| Configuration |'));cols=[x.strip()for x in header.strip('|').split('|')];values=[]
  for col in cols[1:]:
   domain='Factuality'if col=='Fact'else col;v=bundle['cells'].get(domain+'.'+arm);values.append(''if not v else f"{v['metrics'][level]['AUROC']*100:.2f}")
  where=max(i for i,x in enumerate(rows)if x.startswith('|'));rows.insert(where+1,'| '+name+' | '+' | '.join(values)+' |');text=text[:begin]+'\n'.join(rows)+'\n'+text[end:]
entry='| '+ident+' | ReProbe Step with fixed-exponential Prefix, complete-trajectory batches | Qwen Logic,Fact,Science | '+str(len(bundle['cells']))+'/3 independently accepted domain cells | [Results]('+ident+'/result/RESULTS.md) |'
rows=text.splitlines();existing=[i for i,x in enumerate(rows)if x.startswith('| '+ident+' |')]
if existing:assert len(existing)==1;rows[existing[0]]=entry
else:
 first=rows.index('## Step TEST AUROC (%)');last=max(i for i,x in enumerate(rows[:first])if x.startswith('|'));rows.insert(last+1,entry)
updated='\n'.join(rows)+'\n'
import re
lines=updated.splitlines();tables={};section=None
for i,line in enumerate(lines):
 if line.startswith('## '):section=line if line.startswith(('## Step TEST','## Prefix TEST'))else None
 if section and line.startswith('|'):
  fields=[v.strip()for v in line.strip('|').split('|')]
  if len(fields)==6 and all(not v or re.fullmatch(r'(?:\*\*)?\d+(?:\.\d+)?(?:\*\*)?',v)for v in fields[1:]):tables.setdefault(section,[]).append((i,fields))
for table in tables.values():
 best={c:max(float(v[c].replace('**',''))for _,v in table if v[c])for c in range(1,6)}
 for i,fields in table:
  for c in range(1,6):
   value=fields[c].replace('**','');fields[c]='**'+value+'**'if value and float(value)==best[c]else value
  lines[i]='| '+' | '.join(fields)+' |'
updated='\n'.join(lines)+'\n';p.write_text(updated);run('diff','--check',cwd=work);run('add','--',rel,'code/ours/'+ident,summary,cwd=work)
changed=git('diff','--cached','--name-only',cwd=work).splitlines();assert all(x==summary or x.startswith((rel+'/','code/ours/'+ident+'/'))for x in changed)
if changed:run('commit','-m','Fix UTF-8 ReProbe reports and record Qwen Logic Fact results and partial Science',cwd=work);commit=git('rev-parse','HEAD',cwd=work);run('push','origin','HEAD:main',cwd=work)
else:commit=git('rev-parse','HEAD',cwd=work)
run('fetch','origin','main');run('merge','--ff-only','origin/main');assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0]
for name,text in bundle['files'].items():assert(repo/name).read_bytes()==text.encode(),name
assert(repo/summary).read_bytes()==updated.encode()
print(json.dumps(dict(status='PUBLISHED_CANONICAL_AND_REMOTE_VERIFIED',commit=commit,accepted=sorted(bundle['cells']),files=len(bundle['files'])+1,time=time.time())))
'''.replace('__BLOB__',repr(blob)).replace('__IDENT__',repr(S.name)).replace('__REL__',repr(rel))
v=json.loads(remote.python(code,timeout=90));(E/'runtime/PUBLICATION.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
