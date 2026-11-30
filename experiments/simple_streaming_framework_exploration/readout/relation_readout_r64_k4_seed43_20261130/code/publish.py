"""Normal Git publication: complete results, readout category, fixed-only main page."""
import sys,json,base64,io,tarfile
from pathlib import Path
P=Path(__file__).resolve().parent.parent
WORKSPACE=next(p for p in P.parents if (p/'MEMORY.md').is_file())
sys.path.insert(0,str(WORKSPACE/'tmp/autodl_control'))
import readout_cetus as c
REMOTE=r'''import json,base64,tarfile,io,subprocess,hashlib,time
from pathlib import Path
repo=Path('/shared/homes/u26487468/streaming_hd');relative='experiments/simple_streaming_framework_exploration/';framework=repo/relative;structure=framework/'structure';readout=framework/'readout';name='relation_readout_r64_k4_seed43_20261130';old=structure/name;leaf=readout/name
oldrel=relative+'structure/'+name;newrel=relative+'readout/'+name
scope=[relative+'README.md',relative+'index.json',relative+'structure/README.md',relative+'structure/index.json',oldrel,relative+'readout']
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
def gitbytes(*args):return subprocess.check_output(['git',*args],cwd=repo)
assert git('branch','--show-current')=='main'
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
assert git('rev-parse','HEAD')==git('rev-parse','origin/main')
assert not git('diff','--name-only','--',*scope),'Preserve unique overlapping edits'
assert not git('diff','--cached','--name-only'),'Preserve staged work'
assert not git('ls-files','--others','--exclude-standard','--',*scope),'Preserve untracked overlapping files'
before=git('rev-parse','HEAD');assert old.exists() and not leaf.exists(),'Inspect previous publication before retrying a move'
mirrorbase=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd')/relative
mirrorold=mirrorbase/'structure'/name;mirror=mirrorbase/'readout'/name
assert not mirror.exists(),'Preserve existing destination in code workspace'
mirror_pins={}
if mirrorold.exists():
 for f in mirrorold.rglob('*'):
  if f.is_file():
   rel=f.relative_to(mirrorold).as_posix();source=old/rel
   assert source.is_file() and f.read_bytes()==source.read_bytes(),'Preserve unique source-workspace edits before move'
   mirror_pins[rel]=hashlib.sha256(f.read_bytes()).hexdigest()
readout.mkdir(exist_ok=True)
subprocess.run(['git','mv','--',oldrel,newrel],cwd=repo,check=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(__PAYLOAD__)),mode='r:gz')as tar:
 for f in tar.getmembers():assert '..'not in Path(f.name).parts and not f.name.startswith('/') and not f.issym() and not f.islnk() and 'runtime'not in Path(f.name).parts and Path(f.name).name!='SPLIT.json'
 tar.extractall(leaf)
domains=['Math','Science','Logic','Multi-hop','Factuality'];entries=json.loads((framework/'references/baselines_seed43.json').read_text())['baseline_entries']
configs=[('Simple Streaming (fixed exponential)',framework/'fixed_exponential_seed43_20261130'),('Simple Streaming (previous-state conditioned)',structure/'previous_state_conditioned_seed43_20261130'),('Simple Streaming (previous-state + current-Step input)',structure/'previous_state_current_step_seed43_20261130'),('Simple Streaming (relation readout r64 k4)',leaf)]
raws={label:{d:json.loads((path/'result'/f'{d}.json').read_text())for d in domains if(path/'result'/f'{d}.json').exists()}for label,path in configs}
label=configs[-1][0];assert set(raws[label])=={'Logic','Factuality'} and all(v['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED'for v in raws[label].values())
for v in raws[label].values():assert v['experiment']=='simple_streaming_framework_exploration/readout/'+name
freeze=json.loads((leaf/'code/SOURCE_FREEZE.json').read_text())
assert all(hashlib.sha256((leaf/'code'/n).read_bytes()).hexdigest()==h for n,h in freeze.items())
tables={}
for category,chosen in [('main',configs[:1]),('structure',configs[:3]),('readout',configs)]:
 tables[category]={}
 for level,title in [('step','Step'),('prefix','Prefix')]:
  rows={}
  for baseline in ['Streaming','Best baseline']:
   rows[baseline]=[]
   for d in domains:
    candidates=[e['AUROC']for e in entries if e['domain']==d and e['level']==level and(baseline=='Best baseline'or e['method']=='Streaming')]
    rows[baseline].append(max(candidates)if candidates else None)
  for config,path in chosen:rows[config]=[raws[config].get(d,{}).get('metrics',{}).get(level,{}).get('AUROC')for d in domains]
  maxima=[max((v[i]for v in rows.values()if v[i]is not None),default=None)for i in range(5)]
  lines=['| Configuration | Math | Science | Logic | Multi-hop | Fact |','|---|---:|---:|---:|---:|---:|']
  for config,values in rows.items():
   cells=[]
   for i,v in enumerate(values):
    cell=''if v is None else f'{v*100:.2f}'
    if v is not None and v==maxima[i]:cell='**'+cell+'**'
    cells.append(cell)
   lines.append('| '+config+' | '+' | '.join(cells)+' |')
  tables[category][title]='\n'.join(lines)
def replace_tables(path,category):
 text=path.read_text()
 for title,table in tables[category].items():
  section=text.index('## '+title+' TEST AUROC (%)');start=text.index('| Configuration |',section);end=text.find('\n',start)
  while end>=0 and text[end+1:end+2]=='|':end=text.find('\n',end+1)
  if end<0:end=len(text)
  text=text[:start]+table+text[end:]
 path.write_text(text)
# Remove the relocated configuration from the structural catalogue only.
path=structure/'README.md';path.write_text('\n'.join(line for line in path.read_text().splitlines()if not line.startswith('| '+name+' |'))+'\n');replace_tables(path,'structure')
path=structure/'index.json';index=json.loads(path.read_text());index['entries']=[x for x in index['entries']if x['id']!=name];path.write_text(json.dumps(index,indent=2)+'\n')
# Main page stops at the fixed-exponential configuration, retaining category links.
path=framework/'README.md';text=path.read_text();lines=[line for line in text.splitlines()if not(line.startswith('| ')and any(x in line for x in ['previous_state_conditioned_seed43_20261130','previous_state_current_step_seed43_20261130',name]))];text='\n'.join(lines)+'\n'
nav='Explore [structure/](structure/README.md) and [readout/](readout/README.md) for configuration-specific experiments and results.'
if nav not in text:text+='\n'+nav+'\n'
text=text.replace('The first previous-state-conditioned Logic/Factuality run is independently accepted. ','')
text=text.replace('Missing cells remain blank; the framework has only been run on Logic and Factuality.','Missing cells remain blank; accepted domain coverage is reported per configuration.')
path.write_text(text);replace_tables(path,'main')
path=framework/'index.json';index=json.loads(path.read_text());index['entries']=[x for x in index['entries']if x['id']=='fixed_exponential_seed43_20261130'];index['structure_index']='structure/index.json';index['readout_index']='readout/index.json';path.write_text(json.dumps(index,indent=2)+'\n')
readout_text='# Simple Streaming: readout exploration\n\nExplore historical readout changes under the corrected-label seed43 protocol. Each experiment keeps its motivation, training parameters, selection protocol and verified results. Reuse accepted controls without refitting.\n\n| ID | Configuration | Domains | Status | Records |\n|---|---|---|---|---|\n| '+name+' | Causal relation readout r64 k4 | Qwen Logic, Fact | Independently CPU accepted | [Experiment]('+name+'/README.md), [results]('+name+'/result/RESULTS.md) |\n\n'
for title,table in tables['readout'].items():readout_text+='## '+title+' TEST AUROC (%)\n\n'+table+'\n\n'
readout_text+='Structural controls are maintained in [structure/](../structure/README.md). Best baseline includes Streaming. Missing cells remain empty; no additional domains are authorized by this record.\n'
(readout/'README.md').write_text(readout_text)
(readout/'index.json').write_text(json.dumps({'framework':'simple_streaming','exploration':'readout','entries':[{'id':name,'configuration':label,'models':['Qwen3.8-27B'],'domains':['Logic','Factuality'],'status':'COMPLETE_INDEPENDENT_CPU_ACCEPTED','specification':name+'/README.md','result_index':name+'/result/index.json','source':name+'/code','matched_control':'../structure/previous_state_conditioned_seed43_20261130/result/index.json','reference_retrained':False,'TEST_model_replayed':False}]},indent=2)+'\n')
for f in [leaf/'README.md',leaf/'result/RESULTS.md']:replace_tables(f,'readout')
# Verify the source-workspace old directory is unchanged before moving it.
if mirrorold.exists():
 for rel,h in mirror_pins.items():assert hashlib.sha256((mirrorold/rel).read_bytes()).hexdigest()==h
 mirror.parent.mkdir(parents=True,exist_ok=True);assert mirror.resolve().is_relative_to(mirrorbase.resolve());mirrorold.rename(mirror)
else:mirror.mkdir(parents=True)
for src in leaf.rglob('*'):
 if src.is_file():
  dst=mirror/src.relative_to(leaf);dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():
   rel=src.relative_to(leaf).as_posix();assert dst.read_bytes()==src.read_bytes()or hashlib.sha256(dst.read_bytes()).hexdigest()==mirror_pins.get(rel),'Preserve unique mirror edits'
  dst.write_bytes(src.read_bytes())
subprocess.run(['git','add','--',*[p for p in scope if p!=oldrel]],cwd=repo,check=True)
files=git('diff','--cached','--name-only').splitlines();assert files and all(any(f==p or f.startswith(p+'/')for p in scope)for f in files)
assert not any(f.endswith(('.pt','.npz','.npy'))or f.endswith('/SPLIT.json')or '/runtime/'in f for f in files)
assert not old.exists() and leaf.exists();assert list(tables['main']['Step'].splitlines()[2:])[2].startswith('| Simple Streaming (fixed exponential) |')
subprocess.run(['git','commit','-m','Report Qwen Logic relation readout and organize readout exploration'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
actual=git('ls-remote','origin','refs/heads/main').split()[0];assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==actual
for d,row in raws[label].items():assert json.loads(gitbytes('show',commit+':'+newrel+'/result/'+d+'.json'))['metrics']==row['metrics']
receipt={'status':'PUBLISHED_NORMAL_CANONICAL_GIT','before':before,'commit':commit,'HEAD':commit,'origin_main':commit,'actual_remote':actual,'new_path':newrel,'old_path_removed':True,'main_table_configurations':['Streaming','Best baseline','Simple Streaming (fixed exponential)'],'both_domains_independently_accepted':True,'source_manifest_verified':True,'time':time.time()}
reports=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/simple_streaming_relation_r64_k4_seed43_20261130/reports');reports.mkdir(parents=True,exist_ok=True)
prior=reports/'PUBLICATION.json'
if prior.exists()and not(reports/'PUBLICATION.Factuality.json').exists():(reports/'PUBLICATION.Factuality.json').write_bytes(prior.read_bytes())
prior.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
'''
if __name__=='__main__':
    index=json.loads((P/'result/index.json').read_text());assert index['status']=='COMPLETE_INDEPENDENT_CPU_ACCEPTED'
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz')as tar:
        for f in P.rglob('*'):
            if f.is_file()and 'runtime'not in f.parts and '__pycache__'not in f.parts and f.name!='SPLIT.json'and f.suffix!='.pyc':tar.add(f,arcname=f.relative_to(P).as_posix())
    result=c.python(REMOTE.replace('__PAYLOAD__',repr(base64.b64encode(buffer.getvalue()).decode())),145)
    receipt=json.loads(result);(P/'runtime/PUBLICATION_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print(result)
