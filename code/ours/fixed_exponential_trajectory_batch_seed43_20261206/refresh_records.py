from pathlib import Path
import json
w=next(p for p in Path(__file__).resolve().parents if (p/'MEMORY.md').exists());e=w/'experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_batch_seed43_20261206'
results={d:json.loads((e/'result'/(d+'.json')).read_text()) for d in ['Logic','Factuality','Science'] if (e/'result'/(d+'.json')).exists()};assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' for v in results.values())
status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(results)==3 else 'PARTIAL_INDEPENDENTLY_ACCEPTED';index=dict(status=status,configuration='FixedExponentialTrajectoryBatch',completed_domains=sorted(results),pending_domains=[d for d in ['Logic','Factuality','Science'] if d not in results],results=[dict(domain=d,path=d+'.json',status=v['status']) for d,v in results.items()]);(e/'result/index.json').write_text(json.dumps(index,indent=2))
t=(e/'README.md').read_text(encoding='utf-8');lines=t.splitlines();level=None
for i,line in enumerate(lines):
 if line.startswith('## Step TEST'):level='step'
 elif line.startswith('## Prefix TEST'):level='prefix'
 elif line.startswith('## '):level=None
 if line.startswith('| Fixed exponential, trajectory batch |'):lines[i]=line.replace('PREPARED',status).replace('RUNNING',status).replace('PARTIAL_INDEPENDENTLY_ACCEPTED',status)
 if level and line.startswith('|Fixed exponential (trajectory batch)|'):lines[i]='|Fixed exponential (trajectory batch)|'+'|'.join('' if d not in results else f"{results[d]['metrics'][level]['AUROC']*100:.2f}" for d in ['Math','Science','Logic','Multi-hop','Factuality'])+'|'
 for d,v in results.items():
  if line.startswith('|'+d+'|'):lines[i]='|'+d+'|'+str(v['selection']['layer'])+'|'+'|'.join(f"{v['decomposition'][lv][k]*100:.2f}" for lv,k in [('step','A_pre'),('step','A_post'),('prefix','A_pre'),('prefix','A_post')])+'|'
t='\n'.join(lines)+'\n';(e/'README.md').write_text(t,encoding='utf-8');(e/'result/RESULTS.md').write_text(t,encoding='utf-8');print(json.dumps(index))
