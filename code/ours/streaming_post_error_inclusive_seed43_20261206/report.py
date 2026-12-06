"""Build numerical reports only from independently accepted cells."""
from pathlib import Path
import json
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments'/S.name;R=E/'result'
domains=['Math','Science','Multi-hop','Logic','Factuality'];accepted={}
for d in ['Logic','Factuality','Science']:
 for level in ['step','prefix']:
  p=R/(d+'.'+level+'.json')
  if p.exists():
   v=json.loads(p.read_text());assert v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED';accepted[d+'.'+level]=v
refs={v['domain']+'.'+v['level']:dict(AUROC=v['A_post'],method=v['method'])for v in json.loads((R/'BEST_BASELINE_REFERENCE.json').read_text())['rows']}
status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(accepted)==6 else'PARTIAL_INDEPENDENTLY_ACCEPTED'
text='# Streaming: first-error-inclusive supervision and evaluation\n\n'+status+'. Qwen, corrected whole-family Random43. TRAIN/VAL/TEST all retain the first confirmed Step1 and every later valid position. Error-free trajectories are excluded; recovery does not end eligibility. Original causal token history is preserved for pooled features. This is not the previous conditional recovery probe.\n\nNew-model AUROC (%) is measured on the first-error-inclusive TEST cohort. The reference row reports the original A_post of the best completed baseline by overall AUROC; no same-cohort-recomputed reference column is displayed. Unfinished cells are empty.\n'
for level in ['step','prefix']:
 text+='\n## '+level.title()+' TEST AUROC\n\n| Configuration | Math | Science | Multi-hop | Logic | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 for name in ['Best baseline: original A_post','Streaming, first-error-inclusive training']:
  vals=[]
  for d in domains:
   k=d+'.'+level;v=refs.get(k,{})if name.startswith('Best')else accepted.get(k,{})
   m=v if name.startswith('Best')else v.get('metrics',{});a=m.get('AUROC');vals.append(''if a is None else f'{a*100:.2f}')
  text+='| '+name+' | '+' | '.join(vals)+' |\n'
text+='\nBest-baseline identities (Step / Prefix): '+ '; '.join(d+': '+refs.get(d+'.step',{}).get('method','unavailable')+' / '+refs.get(d+'.prefix',{}).get('method','unavailable')for d in domains)+'. See BEST_BASELINE_REFERENCE.json for the public source and selection values.\n'
text+='\n## Selected models and cohort sizes\n\n| Domain | Arm | Layer | Native update/epoch | VAL AUROC (%) | TEST AUROC (%) | TEST AP (%) | TRAIN / VAL / TEST positions |\n|---|---|---:|---:|---:|---:|---:|---|\n'
for k,v in accepted.items():
 f=v['selection'];n=v['cohort_counts'];text+=f"| {v['domain']} | {v['level']} | {f['layer']} | {f['weight']} | {f['AUROC']*100:.2f} | {v['metrics']['AUROC']*100:.2f} | {v['metrics']['AP']*100:.2f} | "+' / '.join(str(n[p]['positions'])for p in ['train','val','test'])+' |\n'
text+='\n## Protocol and limits\n\nOriginal Streaming: independent 64-layer Step/Prefix sweeps, per-position L2 normalization; Step observed LBFGS100 with strong-Wolfe and regularizer1e-4. Prefix uses a frozen selected Step teacher, LBFGS100 initialization and 20 AdamW epochs at lr.001/wd.01, batches of64 trajectories, terminal weight30 and alarm-sync coefficient120. Masked VAL AUROC then AP selects each arm; the original exact-tie guard is retained. Selected TEST runs once per arm/domain. Independent acceptance recomputes selection, metrics, IDs, labels, coverage and hashes from saved predictions without model replay.\n\nReference rows report the original A_post from the published baseline decomposition; no reference model replay is performed. Complete current TRAIN/VAL/TEST ID, label and family assignments match the original Logic/Fact runs. Under complete consistent labels, first-error-inclusive AUROC equals A_post. The actual retained-position masks differ slightly because some retained Prefix1 states precede the first retained Step1; the cohort identity record preserves exact counts. Consequently the displayed reference/new differences are descriptive rather than exact same-position effects. Original heads were selected on all-position VAL, whereas masked heads use masked VAL, so training and selection both change. Historical TEST has already been inspected. No universal mechanism or statistical-significance claim.\n\nAt most four GPUs, approved aggregate<=3.56USD/hour, original one-hour target, with a direct-human-approved maximum30minute extension after a disk-quota interruption; a subsequent direct-human-approved two-GPU continuation of at most15minutes and0.45USD for unfinished Science Prefix only; immediate termination on completion. All original token banks and all c pools remain. The human explicitly authorized retiring this experiment\'s completed, strictly VAL-dominated duplicate e caches, retaining every current-best teacher e cache and all models/predictions/results; per-file hashes and domination evidence remain in the private retirement ledger. Only executable source/configuration and aggregate numerical reports are public.\n'
(R/'RESULTS.md').write_text(text,encoding='utf-8');(R/'index.json').write_text(json.dumps(dict(status=status,completed=sorted(accepted),expected_cells=6,results='RESULTS.md',extra_model_replay='WAIVED_BY_DIRECT_HUMAN'),indent=2)+'\n')
for p in [S/'config.json',E/'config.json']:
 v=json.loads(p.read_text());v['status']=status;v['completed']=sorted(accepted);p.write_text(json.dumps(v,indent=2)+'\n')
p=E/'README.md';t=p.read_text().split('\n## Accepted results')[0];lines=t.splitlines()
for i,line in enumerate(lines):
 if line.startswith('| Streaming post-error inclusive |'):lines[i]='| Streaming post-error inclusive | First Step1 inclusive and later valid positions | Identical first-error-inclusive mask | '+status+' |'
 if line.startswith('| Original Streaming reference |')or line.startswith('| Best baseline reference |'):lines[i]='| Best baseline reference | Historical accepted fits, highest overall AUROC per domain/arm | Original A_post from published decomposition | Verified public source |'
t='\n'.join(lines)+'\n\n## Accepted results\n\n[Results and original A_post reference](result/RESULTS.md). Status: '+status+'.\n';p.write_text(t,encoding='utf-8')
print(json.dumps(dict(status=status,completed=list(accepted))))
