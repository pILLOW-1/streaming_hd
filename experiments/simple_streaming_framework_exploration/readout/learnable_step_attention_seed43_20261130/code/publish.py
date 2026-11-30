"""Scoped normal publication for independently accepted learnable aggregation results."""
import sys,json,base64,io,tarfile
from pathlib import Path
P=Path(__file__).resolve().parent.parent;WORKSPACE=next(p for p in P.parents if(p/'MEMORY.md').is_file());sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'));import readout_cetus as c
REMOTE=r'''import json,base64,tarfile,io,subprocess,hashlib,time
from pathlib import Path
repo=Path('/shared/homes/u26487468/streaming_hd');base='experiments/simple_streaming_framework_exploration/';framework=repo/base;structure=framework/'structure';readout=framework/'readout';name='learnable_step_attention_seed43_20261130';leaf=readout/name;rel=base+'readout/'+name
scope=[base+'readout/README.md',base+'readout/index.json',rel]
def git(*a):return subprocess.check_output(['git',*a],cwd=repo,text=True).strip()
assert git('branch','--show-current')=='main';subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
assert git('rev-parse','HEAD')==git('rev-parse','origin/main');assert not git('diff','--name-only','--',*scope),'Preserve overlapping edits';assert not git('diff','--cached','--name-only'),'Preserve staged work';assert not git('ls-files','--others','--exclude-standard','--',*scope),'Preserve untracked overlapping work'
before=git('rev-parse','HEAD');main=(framework/'README.md').read_text()
for title in ['Step','Prefix']:
 lines=main.split('## '+title+' TEST AUROC (%)',1)[1].splitlines();start=next(i for i,l in enumerate(lines)if l.startswith('| Configuration |'));labels=[]
 for line in lines[start+2:]:
  if not line.startswith('|'):break
  labels.append(line.split('|')[1].strip())
 assert labels==['Streaming','Best baseline','Simple Streaming (fixed exponential)'],'Preserve requested fixed-only main display'
leaf.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(__PAYLOAD__)),mode='r:gz')as tar:
 for f in tar.getmembers():assert '..'not in Path(f.name).parts and not f.name.startswith('/')and not f.issym()and not f.islnk()and 'runtime'not in Path(f.name).parts and Path(f.name).name!='SPLIT.json'
 tar.extractall(leaf)
domains=['Math','Science','Logic','Multi-hop','Factuality'];baseline=json.loads((framework/'references/baselines_seed43.json').read_text())['baseline_entries']
configs=[('Simple Streaming (fixed exponential)',framework/'fixed_exponential_seed43_20261130'),('Simple Streaming (previous-state conditioned)',structure/'previous_state_conditioned_seed43_20261130'),('Simple Streaming (relation readout r64 k4)',readout/'relation_readout_r64_k4_seed43_20261130'),('Simple Streaming (c + relation readout r16 k4)',readout/'relation_readout_c_memory_r16_k4_seed43_20261130'),('Simple Streaming (learnable Step aggregation)',readout/'learnable_step_attention_seed43_20261130'),('Simple Streaming (learnable Prefix over Steps)',readout/'learnable_prefix_step_attention_seed43_20261130')]
raws={label:{d:json.loads((path/'result'/f'{d}.json').read_text())for d in domains if(path/'result'/f'{d}.json').exists()}for label,path in configs};label='Simple Streaming (learnable Step aggregation)';accepted=raws[label];assert accepted and set(accepted)<={'Logic','Factuality'}and all(v['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED'for v in accepted.values())
freeze=json.loads((leaf/'code/SOURCE_FREEZE.json').read_text());assert all(hashlib.sha256((leaf/'code'/n).read_bytes()).hexdigest()==h for n,h in freeze.items());tables={}
for level,title in [('step','Step'),('prefix','Prefix')]:
 rows={}
 for b in ['Streaming','Best baseline']:
  rows[b]=[]
  for d in domains:
   values=[v['AUROC']for v in baseline if v['domain']==d and v['level']==level and(b=='Best baseline'or v['method']=='Streaming')];rows[b].append(max(values)if values else None)
 for config,path in configs:rows[config]=[raws[config].get(d,{}).get('metrics',{}).get(level,{}).get('AUROC')for d in domains]
 maxima=[max((v[i]for v in rows.values()if v[i]is not None),default=None)for i in range(5)];lines=['| Configuration | Math | Science | Logic | Multi-hop | Fact |','|---|---:|---:|---:|---:|---:|']
 for config,values in rows.items():
  cells=[]
  for i,v in enumerate(values):
   text=''if v is None else f'{v*100:.2f}'
   if v is not None and v==maxima[i]:text='**'+text+'**'
   cells.append(text)
  lines.append('| '+config+' | '+' | '.join(cells)+' |')
 tables[title]='\n'.join(lines)
def update(path):
 text=path.read_text()
 for title,table in tables.items():
  start=text.index('| Configuration |',text.index('## '+title+' TEST AUROC (%)'));end=text.find('\n',start)
  while end>=0 and text[end+1:end+2]=='|':end=text.find('\n',end+1)
  if end<0:end=len(text)
  text=text[:start]+table+text[end:]
 path.write_text(text)
for f in [readout/'README.md',leaf/'README.md',leaf/'result/RESULTS.md']:update(f)
p=readout/'README.md';text=p.read_text();row='| '+name+' | Legacy MLP Step aggregation | Qwen '+', '.join(sorted(accepted))+' | '+('Complete'if len(accepted)==2 else 'Partial')+' independently accepted | [Experiment]('+name+'/README.md), [results]('+name+'/result/RESULTS.md) |';lines=text.splitlines();hits=[i for i,l in enumerate(lines)if l.startswith('| '+name+' |')]
if hits:lines[hits[0]]=row
else:
 i=max(i for i,l in enumerate(lines)if l.startswith('| ')and' | [Experiment]('in l);lines.insert(i+1,row)
p.write_text('\n'.join(lines)+'\n')
p=readout/'index.json';index=json.loads(p.read_text());entry={'id':name,'configuration':label,'models':['Qwen3.8-27B'],'domains':sorted(accepted),'status':'COMPLETE_INDEPENDENT_CPU_ACCEPTED'if len(accepted)==2 else 'PARTIAL_INDEPENDENT_CPU_ACCEPTED','specification':name+'/README.md','result_index':name+'/result/index.json','source':name+'/code','matched_control':'../structure/previous_state_conditioned_seed43_20261130/result/index.json','reference_retrained':False,'TEST_model_replayed':False};index['entries']=[e for e in index['entries']if e['id']!=name]+[entry];p.write_text(json.dumps(index,indent=2)+'\n')
# Only replace mirrored bytes that match the prior normal Git version or this exact source.
mirrorrepo=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd');mirror_targets=[(src,mirrorrepo/src.relative_to(repo))for src in leaf.rglob('*')if src.is_file()]+[(readout/f,mirrorrepo/base/'readout'/f)for f in ['README.md','index.json']]
for src,dst in mirror_targets:
 if dst.exists()and dst.read_bytes()!=src.read_bytes():
  old=subprocess.run(['git','show',before+':'+src.relative_to(repo).as_posix()],cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.PIPE);assert old.returncode==0 and dst.read_bytes()==old.stdout,'Preserve unique source-workspace edits'
for src,dst in mirror_targets:dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
subprocess.run(['git','add','--',*scope],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);files=git('diff','--cached','--name-only').splitlines();assert files and all(any(f==p or f.startswith(p+'/')for p in scope)for f in files);assert not any(f.endswith(('.pt','.npz','.npy'))or f.endswith('/SPLIT.json')or '/runtime/'in f for f in files)
subprocess.run(['git','commit','-m','Report Qwen '+('Logic Fact'if len(accepted)==2 else next(iter(accepted)))+' learnable Step aggregation results'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
actual=git('ls-remote','origin','refs/heads/main').split()[0];assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==actual;assert main==(framework/'README.md').read_text()
receipt={'status':'PUBLISHED_NORMAL_CANONICAL_GIT','before':before,'commit':commit,'HEAD':commit,'origin_main':commit,'actual_remote':actual,'new_path':rel,'accepted_domains':sorted(accepted),'main_fixed_only_unchanged':True,'source_manifest_verified':True,'source_workspace_synced':True,'time':time.time()};reports=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/simple_streaming_learnable_step_attention_seed43_20261130/reports');reports.mkdir(parents=True,exist_ok=True)
(reports/('PUBLICATION.'+str(len(accepted))+'domains.json')).write_text(json.dumps(receipt,indent=2)+'\n');(reports/'PUBLICATION.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
'''
if __name__=='__main__':
    import hashlib
    code=P/'code';freeze={f.relative_to(code).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in code.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name not in ['SPLIT.json','SOURCE_FREEZE.json']}
    assert freeze['worker.py']=='3f5e0cf0e3f6a13cc599118f8499880b7b8bbcb2c8835a5d4aff98497e6b7dce'
    (code/'SOURCE_FREEZE.json').write_text(json.dumps(freeze,indent=2)+'\n')
    validation=P/'result/validation.json'
    if validation.exists():
        value=json.loads(validation.read_text());value['source_manifest_SHA256']=hashlib.sha256((code/'SOURCE_FREEZE.json').read_bytes()).hexdigest();value['source_files']=len(freeze);validation.write_text(json.dumps(value,indent=2)+'\n');idxpath=P/'result/index.json';idx=json.loads(idxpath.read_text());idx['auxiliary_reports']=[{'file':'validation.json','SHA256':hashlib.sha256(validation.read_bytes()).hexdigest()}];idxpath.write_text(json.dumps(idx,indent=2)+'\n')
    index=json.loads((P/'result/index.json').read_text());assert index['status']in ['PARTIAL_INDEPENDENT_CPU_ACCEPTED','COMPLETE_INDEPENDENT_CPU_ACCEPTED'];buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz')as tar:
        for f in P.rglob('*'):
            if f.is_file()and 'runtime'not in f.parts and '__pycache__'not in f.parts and f.name!='SPLIT.json'and f.suffix!='.pyc':tar.add(f,arcname=f.relative_to(P).as_posix())
    import subprocess
    process=subprocess.run(c.command('/usr/bin/python3.12 -I -S -','hpc-login02.hpc.uts.edu.au'),input=REMOTE.replace('__PAYLOAD__',repr(base64.b64encode(buffer.getvalue()).decode())),text=True,encoding='utf-8',capture_output=True,timeout=240);assert process.returncode==0,process.stderr[-1800:];result=process.stdout;receipt=json.loads(result);(P/'runtime'/('PUBLICATION_VERIFIED.'+str(index['domains'])+'domains.json')).write_text(json.dumps(receipt,indent=2)+'\n');(P/'runtime/PUBLICATION_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print(result)
