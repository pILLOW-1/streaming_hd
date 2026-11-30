"""Publish only this new configuration and merge its row into current views."""
import sys,json,base64,io,tarfile
from pathlib import Path
P=Path(__file__).resolve().parent.parent
WORKSPACE=next(p for p in P.parents if (p/'MEMORY.md').is_file())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'))
import readout_cetus as c

REMOTE=r'''import json,base64,tarfile,io,subprocess,hashlib,time
from pathlib import Path
repo=Path('/shared/homes/u26487468/streaming_hd');framework=repo/'experiments/simple_streaming_framework_exploration';structure=framework/'structure'
name='relation_readout_r64_k4_seed43_20261130';leaf=structure/name
relative='experiments/simple_streaming_framework_exploration/'
scope=[relative+'README.md',relative+'index.json',relative+'structure/README.md',relative+'structure/index.json',relative+'structure/'+name]
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
assert git('branch','--show-current')=='main'
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
assert git('rev-parse','HEAD')==git('rev-parse','origin/main')
assert not git('diff','--name-only','--',*scope),'Preserve unique overlapping edits'
assert not git('diff','--cached','--name-only'),'Preserve existing staged work'
before=git('rev-parse','HEAD');leaf.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(__PAYLOAD__)),mode='r:gz') as tar:
 for f in tar.getmembers():assert '..' not in Path(f.name).parts and not f.name.startswith('/') and 'runtime' not in Path(f.name).parts and Path(f.name).name!='SPLIT.json'
 tar.extractall(leaf)
domains=['Math','Science','Logic','Multi-hop','Factuality'];entries=json.loads((framework/'references/baselines_seed43.json').read_text())['baseline_entries']
configs=[('Simple Streaming (fixed exponential)',framework/'fixed_exponential_seed43_20261130'),('Simple Streaming (previous-state conditioned)',structure/'previous_state_conditioned_seed43_20261130'),('Simple Streaming (previous-state + current-Step input)',structure/'previous_state_current_step_seed43_20261130'),('Simple Streaming (relation readout r64 k4)',leaf)]
raws={}
for label,path in configs:
 values={}
 for d in domains:
  f=path/'result'/f'{d}.json'
  if f.exists():values[d]=json.loads(f.read_text())
 raws[label]=values
assert set(raws[configs[-1][0]]) and set(raws[configs[-1][0]])<={'Logic','Factuality'}
assert all(x['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED' for x in raws[configs[-1][0]].values())
tables={}
for level,title in [('step','Step'),('prefix','Prefix')]:
 rows={}
 for label in ['Streaming','Best baseline']:
  rows[label]=[]
  for d in domains:
   candidates=[e['AUROC'] for e in entries if e['domain']==d and e['level']==level and (label=='Best baseline' or e['method']=='Streaming')]
   rows[label].append(max(candidates) if candidates else None)
 for label,path in configs:rows[label]=[raws[label].get(d,{}).get('metrics',{}).get(level,{}).get('AUROC') for d in domains]
 maxima=[max((v[i] for v in rows.values() if v[i] is not None),default=None) for i in range(5)]
 lines=['| Configuration | Math | Science | Logic | Multi-hop | Fact |','|---|---:|---:|---:|---:|---:|']
 for label,values in rows.items():
  cells=[]
  for i,v in enumerate(values):
   cell='' if v is None else f'{v*100:.2f}'
   if v is not None and v==maxima[i]:cell='**'+cell+'**'
   cells.append(cell)
  lines.append('| '+label+' | '+' | '.join(cells)+' |')
 tables[title]='\n'.join(lines)
def update_tables(path):
 text=path.read_text()
 for title,table in tables.items():
  start=text.index('## '+title+' TEST AUROC (%)');header=text.index('| Configuration |',start);end=text.find('\n',header)
  while end>=0 and text[end+1:end+2]=='|':end=text.find('\n',end+1)
  if end<0:end=len(text)
  text=text[:header]+table+text[end:]
 path.write_text(text)
for f in [framework/'README.md',structure/'README.md',leaf/'README.md',leaf/'result/RESULTS.md']:update_tables(f)
label=configs[-1][0]
for root,tag in [(framework,'structure/'),(structure,'')]:
 path=root/'README.md';text=path.read_text();lines=text.splitlines()
 row='| '+name+' | Causal Step-summary relation readout r64 k4 | Qwen '+', '.join(sorted(raws[label]))+' | '+('Complete' if len(raws[label])==2 else 'Partial')+' independently CPU accepted | [Experiment]('+tag+name+'/README.md), [results]('+tag+name+'/result/RESULTS.md) |'
 hits=[i for i,line in enumerate(lines) if line.startswith('| '+name+' |')]
 if hits:lines[hits[0]]=row
 else:
  i=next(i for i,line in enumerate(lines) if line.startswith('| previous_state_conditioned_seed43_20261130 |'));lines.insert(i+1,row)
 path.write_text('\n'.join(lines)+'\n')
 path=root/'index.json';index=json.loads(path.read_text());entry=dict(id=name,configuration=label,models=['Qwen3.8-27B'],domains=sorted(raws[label]),status=('COMPLETE_INDEPENDENT_CPU_ACCEPTED' if len(raws[label])==2 else 'PARTIAL_INDEPENDENT_CPU_ACCEPTED'),specification=tag+name+'/README.md',result_index=tag+name+'/result/index.json',source=tag+name+'/code',control='previous_state_conditioned_seed43_20261130',reference_retrained=False,TEST_model_replayed=False)
 index['entries']=[x for x in index['entries'] if x['id']!=name]+[entry];path.write_text(json.dumps(index,indent=2)+'\n')
mirror_pre=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd')/relative/'structure'/name
for src in leaf.rglob('*'):
 if src.is_file():
  dst=mirror_pre/src.relative_to(leaf)
  if dst.exists() and dst.read_bytes()!=src.read_bytes():
   prior=subprocess.run(['git','show',before+':'+src.relative_to(repo).as_posix()],cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   assert prior.returncode==0 and dst.read_bytes()==prior.stdout,'Preserve unique source-workspace edits before publication'
subprocess.run(['git','add','--',*scope],cwd=repo,check=True)
files=git('diff','--cached','--name-only').splitlines();assert files and all(any(x==p or x.startswith(p+'/') for p in scope) for x in files)
assert not any(x.endswith(('.pt','.npz','.npy')) or x.endswith('/SPLIT.json') or '/runtime/' in x for x in files)
subprocess.run(['git','commit','-m','Report Qwen Logic Fact causal relation readout r64 top4 results'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
actual=git('ls-remote','origin','refs/heads/main').split()[0];assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==actual
mirror=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd')/relative/'structure'/name
for src in leaf.rglob('*'):
 if src.is_file():
  dst=mirror/src.relative_to(leaf);dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists() and dst.read_bytes()!=src.read_bytes():
   prior=subprocess.run(['git','show',before+':'+src.relative_to(repo).as_posix()],cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   assert prior.returncode==0 and dst.read_bytes()==prior.stdout,'Preserve unique source-workspace edits'
  if not dst.exists() or dst.read_bytes()!=src.read_bytes():dst.write_bytes(src.read_bytes())
receipt=dict(status='PUBLISHED_NORMAL_CANONICAL_GIT',before=before,commit=commit,HEAD=commit,origin_main=commit,actual_remote=actual,new_files=len(files),previous_configurations_preserved=True,time=time.time())
reports=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/simple_streaming_relation_r64_k4_seed43_20261130/reports');reports.mkdir(parents=True,exist_ok=True);(reports/'PUBLICATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''

if __name__=='__main__':
    index=json.loads((P/'result/index.json').read_text());assert index['status'] in ['PARTIAL_INDEPENDENT_CPU_ACCEPTED','COMPLETE_INDEPENDENT_CPU_ACCEPTED']
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
        for f in P.rglob('*'):
            if f.is_file() and 'runtime' not in f.parts and '__pycache__' not in f.parts and f.name!='SPLIT.json' and f.suffix!='.pyc':tar.add(f,arcname=f.relative_to(P).as_posix())
    result=c.python(REMOTE.replace('__PAYLOAD__',repr(base64.b64encode(buffer.getvalue()).decode())),145)
    receipt=json.loads(result);(P/'runtime/PUBLICATION_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print(result)
