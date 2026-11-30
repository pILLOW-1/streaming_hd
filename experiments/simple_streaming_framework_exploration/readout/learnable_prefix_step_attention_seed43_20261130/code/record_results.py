"""Publishable numeric records from independently accepted saved predictions."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent.parent;returned=root/'runtime/returned';result=root/'result';result.mkdir(exist_ok=True)
for domain in ['Logic','Factuality']:
 acceptance=returned/'reports'/('INDEPENDENT_ACCEPTANCE.'+domain+'.json')
 if not acceptance.exists():continue
 row=json.loads(acceptance.read_text())[0];assert row['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED' and row['validated_candidates']==64
 row['method']='Simple Streaming (learnable Prefix over Steps)';row['experiment']='simple_streaming_framework_exploration/readout/'+root.name
 row['readout_change']={'parameters':1327108,'stop_gradient':True,'all_original_steps':True,'aggregation':'previous_MLP_BN_ReLU_Dropout_softmax','arm':'fixed_step_learnable_prefix_over_steps'}
 diag=returned/'reports'/('HISTORY_STATE_DIAGNOSTICS.'+domain+'.json')
 if diag.exists():row['history_diagnostics']=json.loads(diag.read_text())[domain]
 row['worker_SHA256']=hashlib.sha256((root/'code/worker_v3.py').read_bytes()).hexdigest();row['runtime_versions']={v:hashlib.sha256((root/'code'/v).read_bytes()).hexdigest()for v in ['worker_v1.py','worker_v2.py','worker_v3.py']}
 (result/(domain+'.json')).write_text(json.dumps(row,indent=2)+'\n')
files=[result/(d+'.json') for d in ['Logic','Factuality'] if (result/(d+'.json')).exists()];domains=[p.stem for p in files];assert domains
status='COMPLETE_INDEPENDENT_CPU_ACCEPTED' if len(domains)==2 else 'PARTIAL_INDEPENDENT_CPU_ACCEPTED'
index={'experiment':'simple_streaming_framework_exploration/readout/'+root.name,'status':status,'outputs':2*len(domains),'domains':len(domains),'pending_domains':[d for d in ['Logic','Factuality']if d not in domains],'entries':[{'file':p.name,'SHA256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],'baseline_reference':'../../../references/baselines_seed43.json','matched_control':'../../../structure/previous_state_conditioned_seed43_20261130/result/index.json','TEST_model_replayed':False}
(result/'index.json').write_text(json.dumps(index,indent=2)+'\n')
config=json.loads((root/'config.json').read_text());config['status']=status;config['completed_domains']=domains;(root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
text=(root/'README.md').read_text();a=text.index('Status:');b=text.index('\n\n## Motivation',a)
text=text[:a]+'Status: '+status+'. Completed: '+', '.join(domains)+'. Pending: '+(', '.join(index['pending_domains']) or 'none')+'. Each completed domain has64 verified candidates and one frozen selected TEST.'+text[b:]
# Only accepted rows receive values.
for level,title in [('step','Step'),('prefix','Prefix')]:
 a=text.index('## '+title+' TEST AUROC (%)');b=text.find('\n## ',a+1);b=len(text)if b<0 else b
 part=text[a:b];lines=part.splitlines()
 for i,line in enumerate(lines):
  if line.startswith('| Simple Streaming (learnable Prefix over Steps) |'):
   cells=[]
   for domain in ['Math','Science','Logic','Multi-hop','Factuality']:
    f=result/(domain+'.json');cells.append('' if not f.exists() else format(json.loads(f.read_text())['metrics'][level]['AUROC']*100,'.2f'))
   lines[i]='| Simple Streaming (learnable Prefix over Steps) | '+' | '.join(cells)+' |'
 text=text[:a]+'\n'.join(lines)+('\n' if b<len(text) else '')+text[b:]
(root/'README.md').write_text(text)
(result/'RESULTS.md').write_text('# Verified Qwen relation-readout results\n\n'+text[text.index('Status:'):])
print(json.dumps({'status':status,'domains':domains,'metrics':{d:json.loads((result/(d+'.json')).read_text())['metrics']for d in domains}}))
