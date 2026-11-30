"""Normal scoped publication, preserving the canonical checkout's other work."""
import json,base64,tarfile,io,sys
from pathlib import Path
P=Path(__file__).resolve().parent.parent
WORKSPACE=next(p for p in P.parents if (p/'MEMORY.md').is_file())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'))
import readout_cetus as c

def main():
    # Results must already be independently CPU accepted locally.
    index=json.loads((P/'result/index.json').read_text());assert index['status']=='COMPLETE_INDEPENDENT_CPU_ACCEPTED'
    files=[p for p in P.parent.rglob('*') if p.is_file() and 'runtime' not in p.parts and '__pycache__' not in p.parts and p.name!='SPLIT.json' and p.suffix!='.pyc']
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
        for f in files:tar.add(f,arcname=f.relative_to(P.parent).as_posix())
    payload=base64.b64encode(buffer.getvalue()).decode()
    code=REMOTE_CODE.replace('__PAYLOAD__',repr(payload))
    print(c.python(code,140))

REMOTE_CODE=r'''import json,base64,tarfile,io,subprocess,hashlib,re,time
from pathlib import Path
repo=Path('/shared/homes/u26487468/streaming_hd')
framework=repo/'experiments/simple_streaming_framework_exploration'
structure=framework/'structure'
leaf=structure/'previous_state_conditioned_seed43_20261130'
scope=['experiments/simple_streaming_framework_exploration/README.md','experiments/simple_streaming_framework_exploration/index.json','experiments/simple_streaming_framework_exploration/structure']
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
assert git('branch','--show-current')=='main'
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
assert git('rev-parse','HEAD')==git('rev-parse','origin/main')
assert not git('diff','--name-only','--',*scope),'Preserve pre-existing overlapping unstaged work'
assert not git('diff','--cached','--name-only'),'Preserve pre-existing staged work'
before=git('rev-parse','HEAD');leaf.mkdir(parents=True,exist_ok=True)
blob=base64.b64decode(__PAYLOAD__)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
 for member in tar.getmembers():assert '..' not in Path(member.name).parts and not member.name.startswith('/') and 'runtime' not in Path(member.name).parts and Path(member.name).name!='SPLIT.json'
 tar.extractall(structure)
results={d:json.loads((leaf/'result'/f'{d}.json').read_text()) for d in ['Logic','Factuality']}
assert all(v['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED' for v in results.values())
path=framework/'index.json';index=json.loads(path.read_text());entry=dict(id=leaf.name,configuration='Simple Streaming (previous-state conditioned)',models=['Qwen3.8-27B'],domains=['Logic','Factuality'],status='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED',specification='structure/'+leaf.name+'/README.md',result_index='structure/'+leaf.name+'/result/index.json',source='structure/'+leaf.name+'/code',reference_retrained=False,TEST_model_replayed=False)
index['entries']=[e for e in index['entries'] if e['id']!=leaf.name]+[entry];index['structure_index']='structure/index.json';path.write_text(json.dumps(index,indent=2)+'\n')
path=framework/'README.md';text=path.read_text()
row='| previous_state_conditioned_seed43_20261130 | Previous predicted Prefix state mixes two conditional Prefix heads | Qwen Logic, Factuality | Independently CPU accepted | [Structure exploration](structure/README.md), [results](structure/previous_state_conditioned_seed43_20261130/result/RESULTS.md) |'
lines=text.splitlines();found=False
for i,line in enumerate(lines):
 if line.startswith('| previous_state_conditioned_seed43_20261130 '):lines[i]=row;found=True;break
if not found:
 i=next(i for i,line in enumerate(lines) if line.startswith('| fixed_exponential_seed43_20261130 '));lines.insert(i+1,row)
text='\n'.join(lines)+'\n'
text=text.replace('No further experiment is launched or authorized by this index.','Completed configurations are recorded below; further execution requires its own existing or new authorization.')
text=text.replace('The previous-state-conditioned variant is a design record only.','The previous-state-conditioned Logic/Factuality configuration is independently accepted.')
domains=['Math','Science','Logic','Multi-hop','Factuality'];base=json.loads((framework/'references/baselines_seed43.json').read_text())['baseline_entries']
fixed={}
for d in domains:
 f=framework/'fixed_exponential_seed43_20261130/result'/f'{d}.json'
 if f.exists():fixed[d]=json.loads(f.read_text())
for level,title in [('step','Step'),('prefix','Prefix')]:
 start=text.index('## '+title+' TEST AUROC (%)');end=text.find('\n## ',start+4);end=len(text) if end<0 else end
 section=text[start:end];lines=section.splitlines();label='Simple Streaming (previous-state conditioned)';newrow='| '+label+' | '+' | '.join('' if d not in results else f"{results[d]['metrics'][level]['AUROC']*100:.2f}" for d in domains)+' |'
 matched=False
 for i,line in enumerate(lines):
  if line.startswith('| '+label+' |'):lines[i]=newrow;matched=True
 if not matched:
  i=next(i for i,line in enumerate(lines) if line.startswith('| Simple Streaming (fixed exponential) |'));lines.insert(i+1,newrow)
 raw={}
 for name in ['Streaming','Best baseline','Simple Streaming (fixed exponential)',label]:
  vals=[]
  for d in domains:
   if name==label:v=results.get(d,{}).get('metrics',{}).get(level,{}).get('AUROC')
   elif name.startswith('Simple Streaming'):v=fixed.get(d,{}).get('metrics',{}).get(level,{}).get('AUROC')
   else:
    candidates=[x['AUROC'] for x in base if x['domain']==d and x['level']==level and (name=='Best baseline' or x['method']=='Streaming')]
    v=max(candidates) if candidates else None
   vals.append(v)
  raw[name]=vals
 maxima=[max((v[j] for v in raw.values() if v[j] is not None),default=None) for j in range(5)]
 for i,line in enumerate(lines):
  if not line.startswith('| '):continue
  name=line.split('|')[1].strip()
  if name not in raw:continue
  cells=[]
  for j,v in enumerate(raw[name]):
   cell='' if v is None else f'{v*100:.2f}'
   if v is not None and v==maxima[j]:cell='**'+cell+'**'
   cells.append(cell)
  lines[i]='| '+name+' | '+' | '.join(cells)+' |'
 section='\n'.join(lines)+'\n';text=text[:start]+section+text[end:]
path.write_text(text)
assert 'ours/simple_streaming_framework_exploration' not in str(leaf)
subprocess.run(['git','add','--',*scope],cwd=repo,check=True)
changed=git('diff','--cached','--name-only').splitlines();assert changed and all(any(x==p or x.startswith(p+'/') for p in scope) for x in changed)
assert not any(x.endswith(('.npz','.pt','.npy')) or x.endswith('/SPLIT.json') or '/runtime/' in x for x in changed)
subprocess.run(['git','commit','-m','Report Qwen Logic Fact previous-state Simple Streaming seed43 results'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
actual=git('ls-remote','origin','refs/heads/main').split()[0]
assert commit==git('rev-parse','origin/main')==actual==git('rev-parse','HEAD')
mirror=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd/experiments/simple_streaming_framework_exploration/structure')
for src in structure.rglob('*'):
 if src.is_file():
  dst=mirror/src.relative_to(structure);dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():assert dst.read_bytes()==src.read_bytes(),'Preserve unique code-workspace edit'
  else:dst.write_bytes(src.read_bytes())
receipt=dict(status='PUBLISHED_NORMAL_CANONICAL_GIT',before=before,commit=commit,canonical_HEAD=commit,origin_main=commit,actual_remote=actual,files=changed,time=time.time())
durable=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/simple_streaming_previous_state_seed43_20261130/reports');durable.mkdir(parents=True,exist_ok=True)
(durable/'GIT_PUBLICATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''
if __name__=='__main__':main()
