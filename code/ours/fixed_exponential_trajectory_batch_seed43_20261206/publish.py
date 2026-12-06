"""Publish accepted numerical results with normal local Git and safe canonical FF."""
from pathlib import Path
import sys,json,base64,hashlib,time
WORKSPACE=next(p for p in Path(__file__).resolve().parents if (p/'MEMORY.md').exists())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'));import readout_cetus as remote
source=Path(__file__).resolve().parent;exp=WORKSPACE/'experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_batch_seed43_20261206'
results={d:json.loads((exp/'result'/(d+'.json')).read_text()) for d in ['Logic','Factuality','Science'] if (exp/'result'/(d+'.json')).exists()}
assert results and all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' for v in results.values())
pubexp='experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_batch_seed43_20261206'
payload={}
for p in source.iterdir():
    if p.suffix in ['.py','.json']:payload['code/ours/fixed_exponential_trajectory_batch_seed43_20261206/'+p.name]=p.read_text(encoding='utf-8')
for p in [exp/'README.md',exp/'config.json',*sorted((exp/'result').glob('*'))]:
    if p.is_file() and p.suffix in ['.json','.md']:payload[pubexp+'/'+p.relative_to(exp).as_posix()]=p.read_text(encoding='utf-8')
bundle=base64.b64encode(json.dumps(dict(files=payload,results=results)).encode()).decode()
code=r'''from pathlib import Path
import json,base64,subprocess,time,hashlib,fcntl
bundle=json.loads(base64.b64decode(__BUNDLE__))
repo=Path('/shared/homes/u26487468/streaming_hd');private=Path('/shared/homes/u26487468/agent_uncertainty_quantification')
ident='fixed_exponential_trajectory_batch_seed43_20261206';rel='experiments/simple_streaming_framework_exploration/readout/'+ident
def git(*a,cwd=repo):return subprocess.check_output(['git',*a],cwd=cwd,text=True,stderr=subprocess.PIPE).strip()
def execute(*a,cwd=repo):return subprocess.run(['git',*a],cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
execute('fetch','origin','main')
assert not git('diff','--cached','--name-only'),'Preserve existing staged work; publication blocked'
ahead,behind=map(int,git('rev-list','--left-right','--count','HEAD...origin/main').split());assert ahead==0,'Canonical divergent/ahead commits require owner coordination, never force'
if behind:execute('merge','--ff-only','origin/main')
head=git('rev-parse','HEAD');assert head==git('ls-remote','origin','refs/heads/main').split()[0]
tracked=set(git('diff','--name-only').splitlines());protected={rel+'/README.md',rel+'/result/index.json','experiments/simple_streaming_framework_exploration/readout/README.md','experiments/simple_streaming_framework_exploration/readout/index.json','experiments/simple_streaming_framework_exploration/index.json'}
assert not tracked&protected,'Overlapping canonical work preserved; stop publication'
parent=private/'workspaces/publication_worktrees';parent.mkdir(parents=True,exist_ok=True);work=parent/(ident+'_'+str(time.time_ns()))
execute('worktree','add','--detach',str(work),'origin/main')
for name,text in bundle['files'].items():
 assert name.startswith(('code/ours/'+ident+'/',rel+'/')) and '..' not in Path(name).parts
 p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
readout=work/'experiments/simple_streaming_framework_exploration/readout';path=readout/'README.md';text=path.read_text();method='Fixed exponential (trajectory batch)';domains=['Math','Science','Logic','Multi-hop','Factuality'];results=bundle['results']
def put_row(text,heading,row,needle):
 at=text.index(heading);end=text.find('\n## ',at+len(heading));end=len(text) if end<0 else end
 segment=text[at:end];lines=segment.splitlines();indices=[i for i,l in enumerate(lines) if l.startswith('|')]
 assert indices,heading
 matches=[i for i in indices if needle in lines[i]]
 if matches:assert len(matches)==1;lines[matches[0]]=row
 else:lines.insert(indices[-1]+1,row)
 return text[:at]+'\n'.join(lines)+'\n'+text[end:]
for level,title in [('step','Step'),('prefix','Prefix')]:
 values=['' if d not in results else format(results[d]['metrics'][level]['AUROC']*100,'.2f') for d in domains]
 text=put_row(text,'## '+title+' TEST AUROC','|'+method+'|'+'|'.join(values)+'|',method)
completed=', '.join(results);run_index=json.loads((work/rel/'result/index.json').read_text());tail='; Science stopped at62/64, no TEST' if run_index.get('run_state')=='STOPPED_AT_APPROVED_ONE_HOUR_CAP' else ('; all requested domains complete' if len(results)==3 else '; other cells pending');entry='| '+ident+' | Fixed exponential trajectory batch | Qwen Logic, Fact, Science | Accepted: '+completed+tail+' | [Results]('+ident+'/result/RESULTS.md) |'
text=put_row(text,'# Simple Streaming: readout exploration',entry,'| '+ident+' |');path.write_text(text)
entry=dict(id=ident,configuration=method,models=['Qwen3.8-27B'],domains=list(results),requested_domains=['Logic','Factuality','Science'],pending_domains=[d for d in ['Logic','Factuality','Science'] if d not in results],status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(results)==3 else 'PARTIAL_INDEPENDENTLY_ACCEPTED',result_index=ident+'/result/index.json',source='code/ours/'+ident,matched_control='saved fixed exponential; no refit',TEST_model_replayed=False)
if run_index.get('run_state'):entry.update(run_state=run_index['run_state'],pending_details=run_index.get('pending_details',{}))
for filename,prefix in [(readout/'index.json',''),(work/'experiments/simple_streaming_framework_exploration/index.json','readout/')]:
 v=json.loads(filename.read_text());rows=v['entries'];new=dict(entry)
 if prefix:new['result_index']=prefix+new['result_index']
 found=[i for i,x in enumerate(rows) if x.get('id')==ident]
 if found:assert len(found)==1;rows[found[0]]=new
 else:rows.append(new)
 filename.write_text(json.dumps(v,indent=2)+'\n')
# Keep saved comparator rows exactly aligned with the current canonical readout table.
canonical_reference=(repo/'experiments/simple_streaming_framework_exploration/readout/README.md').read_text()
for target in [work/rel/'README.md',work/rel/'result/RESULTS.md']:
 txt=target.read_text()
 for level,title in [('step','Step'),('prefix','Prefix')]:
  start=canonical_reference.index('## '+title+' TEST AUROC');stop=canonical_reference.find('\n## ',start+5);section=canonical_reference[start:stop if stop>=0 else None]
  for label in ['Streaming','Best baseline','Simple Streaming (fixed exponential)']:
   rows=[l for l in section.splitlines() if l.startswith('| '+label+' |') or l.startswith('|'+label+'|')]
   if not rows:continue
   cells=rows[0].split('|')[2:-1];cells=[x.strip().replace('**','') for x in cells];replacement='|'+('Best baseline (saved reference)' if label=='Best baseline' else label)+'|'+'|'.join(cells)+'|'
   txt=put_row(txt,'## '+title+' TEST AUROC',replacement,'|'+('Best baseline (saved reference)' if label=='Best baseline' else label)+'|')
 target.write_text(txt)
# Independently accepted records must retain exact values in the committed public files.
for domain,record in results.items():assert json.loads((work/rel/'result'/(domain+'.json')).read_text())==record
execute('add','--','code/ours/'+ident,rel,'experiments/simple_streaming_framework_exploration/readout/README.md','experiments/simple_streaming_framework_exploration/readout/index.json','experiments/simple_streaming_framework_exploration/index.json',cwd=work)
files=git('diff','--cached','--name-only',cwd=work).splitlines();assert files
assert all(f.startswith(('code/ours/'+ident+'/',rel+'/')) or f in ['experiments/simple_streaming_framework_exploration/readout/README.md','experiments/simple_streaming_framework_exploration/readout/index.json','experiments/simple_streaming_framework_exploration/index.json'] for f in files)
assert not any(any(part in ['runtime','checkpoints','logs'] for part in Path(f).parts) for f in files)
message='Record Qwen causal encoder one-hour stop, Science62/64 checkpoints and safe pod cleanup' if run_index.get('run_state')=='STOPPED_AT_APPROVED_ONE_HOUR_CAP' else 'Publish Qwen '+', '.join(results)+' fixed exponential trajectory-batch control results and frozen source'
execute('commit','-m',message,cwd=work);commit=git('rev-parse','HEAD',cwd=work)
execute('push','origin','HEAD:main',cwd=work)
execute('fetch','origin','main');execute('merge','--ff-only','origin/main');assert git('rev-parse','HEAD')==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0]==commit
code_root=private/'workspaces/streaming_hd/ours'/ident;code_root.mkdir(parents=True,exist_ok=True)
for name,text in bundle['files'].items():
 if name.startswith('code/ours/'+ident+'/'):
  p=code_root/Path(name).name
  if p.exists() and p.read_text()!=text:
   originals=[]
   for revision in ['7f3d3091fc55e3ceddd254b81137d8c0f3ca33c0','10facb57a6edd7654f737d1bd682df001d709a28',head]:
    try:originals.append(git('show',revision+':'+name))
    except subprocess.CalledProcessError:pass # File may not exist in an earlier publication.
   assert any(p.read_text().strip()==original.strip() for original in originals),'Do not overwrite distinct private source'
   history=code_root/'.history';history.mkdir(exist_ok=True);backup=history/(p.name+'.'+hashlib.sha256(p.read_bytes()).hexdigest());backup.write_bytes(p.read_bytes());p.write_text(text)
  elif not p.exists():p.write_text(text)
receipt=dict(status='PUBLISHED_CANONICAL_REMOTE_AGREE',commit=commit,accepted_domains=list(results),files=files,canonical_unrelated_status=git('status','--porcelain'),worktree=str(work),normal_git=True)
report=private/'experiments/streaming_hd/runs'/ident/'reports';report.mkdir(parents=True,exist_ok=True);(report/('PUBLICATION_'+commit+'.json')).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
'''.replace('__BUNDLE__',repr(bundle))
answer=remote.python(code,timeout=100);print(answer)
result=json.loads(answer);(exp/'runtime'/('PUBLICATION_'+result['commit']+'.json')).write_text(json.dumps(result,indent=2))
