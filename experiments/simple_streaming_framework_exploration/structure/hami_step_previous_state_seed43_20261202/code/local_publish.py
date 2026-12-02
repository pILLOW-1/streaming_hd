from pathlib import Path
import json,base64,subprocess,sys,hashlib
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,'tmp/autodl_control');import readout_cetus as c
accepted_index=json.loads((root/'result/index.json').read_text());assert accepted_index['status']in ['COMPLETE_INDEPENDENT_CPU_ACCEPTED','PARTIAL_INDEPENDENT_CPU_ACCEPTED']
payload={p.relative_to(root).as_posix():base64.b64encode(p.read_bytes()).decode()for p in root.rglob('*')if p.is_file()and(p.relative_to(root).parts[0]in ['code','result']or p.name in ['README.md','configuration.json'])and '__pycache__'not in p.parts and p.name!='SPLIT.json'}
receipts={name:json.loads((root/'runtime'/name).read_text())for name in ['RETURN_RECEIPT.json','TEARDOWN_VERIFIED.json','SOURCE_IDENTITY_GATE.json','PRE_RETURN_RECEIPT.json','EARLY_FACT_RETURN_RECEIPT.json']if(root/'runtime'/name).exists()}
script=r'''from pathlib import Path
import json,subprocess,base64,hashlib,time,re
repo=Path('/shared/homes/u26487468/streaming_hd');base='experiments/simple_streaming_framework_exploration';category=base+'/structure';eid='hami_step_previous_state_seed43_20261202';rel=category+'/'+eid;leaf=repo/rel;mirror=Path('/shared/homes/u26487468/agent_uncertainty_quantification/workspaces/streaming_hd');handoff=Path('/shared/homes/u26487468/agent_uncertainty_quantification/experiments/streaming_hd/runs/'+eid);payload=PAYLOAD;receipts=RECEIPTS;scope=[rel,category+'/README.md',category+'/index.json',base+'/index.json']
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,capture_output=True);subprocess.run(['git','merge','--ff-only','origin/main'],cwd=repo,check=True,capture_output=True);before=git('rev-parse','HEAD');assert before==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0];assert not git('diff','--cached','--name-only');assert not git('status','--porcelain','--',*scope)
main=(repo/base/'README.md').read_bytes()
def targets(name):
 return [leaf/name,mirror/rel/name]+([]if name.startswith('code/')else[handoff/'reports'/name])
for name,b64 in payload.items():
 raw=base64.b64decode(b64)
 prior=subprocess.run(['git','show',before+':'+rel+'/'+name],cwd=repo,capture_output=True)
 for dst in targets(name):
  assert not dst.exists()or dst.read_bytes()==raw or(prior.returncode==0 and dst.read_bytes()==prior.stdout),'Preserve unique existing result/source';dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
accepted_index=json.loads(base64.b64decode(payload['result/index.json']));accepted_domains=sorted({r['domain']for r in accepted_index['results']})
entry=dict(id=eid,configurations=['HaMIStepPreviousState'],models=['Qwen'],domains=['Logic','Factuality'],accepted_domains=accepted_domains,pending_domains=[d for d in ['Logic','Factuality']if d not in accepted_domains],matched_control='Previous-state conditioned and HaMI Step with fixed Prefix',status=accepted_index['status'],result_index=eid+'/result/index.json',reference_retrained=False,TEST_model_replayed=False)
for name in [category+'/index.json',base+'/index.json']:
 p=repo/name;idx=json.loads(p.read_text());v=dict(entry)
 if name==base+'/index.json':v['result_index']='structure/'+v['result_index']
 idx['entries']=[x for x in idx.get('entries',[])if x['id']!=eid]+[v];p.write_text(json.dumps(idx,indent=2)+'\n')
p=repo/category/'README.md';text=p.read_text();row='| '+eid+' | HaMI token Step with detached previous-state-conditioned Prefix | Qwen Logic, Fact | Accepted: '+', '.join(accepted_domains)+' | [Results]('+eid+'/result/RESULTS.md) |'
lines=text.splitlines();matches=[i for i,l in enumerate(lines)if l.startswith('| '+eid+' |')]
if matches:assert len(matches)==1;lines[matches[0]]=row;text='\n'.join(lines)+'\n'
else:
 start=text.index('## Step TEST AUROC (%)');text=text[:start].rstrip()+'\n'+row+'\n\n'+text[start:]
for level,title in [('step','Step'),('prefix','Prefix')]:
 start=text.index('## '+title+' TEST AUROC (%)');end=text.find('\n## ',start+4);end=len(text)if end<0 else end;section=text[start:end];lines=section.splitlines();last=max(i for i,line in enumerate(lines)if line.startswith('| '))
 for arm in ['HaMIStepPreviousState']:
  vals=[]
  for d in ['Math','Science','Logic','Multi-hop','Factuality']:
   f=leaf/'result'/arm/(d+'.json');vals.append(''if not f.exists()else f"{json.loads(f.read_text())['metrics'][level]['AUROC']*100:.2f}")
  label={'HaMIStepPreviousState':'Simple Streaming (HaMI Step + previous-state conditioned)'}[arm];row='| '+label+' | '+' | '.join(vals)+' |';matches=[i for i,l in enumerate(lines)if l.startswith('| '+label+' |')]
  if matches:assert len(matches)==1;lines[matches[0]]=row
  else:last+=1;lines.insert(last,row)
 # Recompute emphasis using displayed values; preserve missing cells and all accepted rows.
 table=[i for i,l in enumerate(lines)if l.startswith('| ')and not l.startswith('| Configuration')]
 maxima=[max([float(lines[i].split('|')[j+2].replace('**','').strip())for i in table if lines[i].split('|')[j+2].replace('**','').strip()],default=None)for j in range(5)]
 for i in table:
  cells=lines[i].replace('**','').split('|')
  for j,m in enumerate(maxima):
   v=cells[j+2].strip()
   if v and float(v)==m:cells[j+2]=' **'+v+'** '
  lines[i]='|'.join(cells)
 text=text[:start]+'\n'.join(lines)+'\n'+text[end:]
p.write_text(text)
for name in [category+'/README.md',category+'/index.json',base+'/index.json']:
 src=repo/name;dst=mirror/name
 if dst.exists()and dst.read_bytes()!=src.read_bytes():
  old=subprocess.run(['git','show',before+':'+name],cwd=repo,capture_output=True);assert old.returncode==0 and old.stdout==dst.read_bytes(),'Preserve unique mirror index'
 dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
for name,value in receipts.items():p=handoff/'reports'/name;p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(value,indent=2))
subprocess.run(['git','add','--',*scope],cwd=repo,check=True,capture_output=True);files=git('diff','--cached','--name-only').splitlines();assert files and all(any(f==s or f.startswith(s+'/')for s in scope)for f in files);assert not any(f.endswith(('.pt','.npz','.npy','SPLIT.json'))or '/runtime/'in f for f in files)
subprocess.run(['git','commit','-m','Report Qwen '+','.join(accepted_domains)+' HaMI Step previous-state conditioned seed43'],cwd=repo,check=True,capture_output=True);commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','HEAD:main'],cwd=repo,check=True,capture_output=True);subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,capture_output=True);assert commit==git('rev-parse','HEAD')==git('rev-parse','origin/main')==git('ls-remote','origin','refs/heads/main').split()[0];assert main==(repo/base/'README.md').read_bytes()
for name,b64 in payload.items():assert all(p.read_bytes()==base64.b64decode(b64)for p in targets(name))
receipt=dict(status='NORMAL_GIT_PUBLISHED_CANONICAL_SYNCHRONIZED_AND_NUMERIC_SOURCE_HANDOFF_VERIFIED',accepted_domains=accepted_domains,commit=commit,HEAD=commit,origin_main=commit,actual_remote=commit,files=files,handoff=str(handoff),raw_arrays_or_weights_exported=False,main_page_unchanged=True,time=time.time());(handoff/'reports/PUBLICATION.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
'''.replace('PAYLOAD',repr(payload)).replace('RECEIPTS',repr(receipts))
p=subprocess.run(c.command('/usr/bin/python3.12 -I -S -','hpc-login02.hpc.uts.edu.au'),input=script,text=True,encoding='utf-8',capture_output=True,timeout=150);assert p.returncode==0,p.stdout[-1000:]+p.stderr[-3000:];v=json.loads(p.stdout);(root/'runtime/PUBLICATION_VERIFIED.json').write_text(json.dumps(v,indent=2)+'\n');(root/'runtime'/('PUBLICATION.'+'.'.join(v['accepted_domains'])+'.json')).write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
