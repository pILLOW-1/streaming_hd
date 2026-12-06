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
refs=json.loads((R/'ORIGINAL_SAVED_REFERENCE.json').read_text())['rows']if(R/'ORIGINAL_SAVED_REFERENCE.json').exists()else{}
status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(accepted)==6 else'PARTIAL_INDEPENDENTLY_ACCEPTED'
text='# Streaming: first-error-inclusive supervision and evaluation\n\n'+status+'. Qwen, corrected whole-family Random43. TRAIN/VAL/TEST all retain the first confirmed Step1 and every later valid position. Error-free trajectories are excluded; recovery does not end eligibility. Original causal token history is preserved for pooled features. This is not the previous conditional recovery probe.\n\nAUROC (%) below is measured on this restricted TEST cohort. Unfinished cells are empty.\n'
for level in ['step','prefix']:
 text+='\n## '+level.title()+' TEST AUROC\n\n| Configuration | Math | Science | Multi-hop | Logic | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 for name in ['Original Streaming, saved same-cohort evaluation','Streaming, first-error-inclusive training']:
  vals=[]
  for d in domains:
   k=d+'.'+level;v=refs.get(k,{})if name.startswith('Original')else accepted.get(k,{})
   m=v if name.startswith('Original')else v.get('metrics',{});a=m.get('AUROC');vals.append(''if a is None else f'{a*100:.2f}')
  text+='| '+name+' | '+' | '.join(vals)+' |\n'
text+='\n## Selected models and cohort sizes\n\n| Domain | Arm | Layer | Native update/epoch | VAL AUROC (%) | TEST AUROC (%) | TEST AP (%) | TRAIN / VAL / TEST positions |\n|---|---|---:|---:|---:|---:|---:|---|\n'
for k,v in accepted.items():
 f=v['selection'];n=v['cohort_counts'];text+=f"| {v['domain']} | {v['level']} | {f['layer']} | {f['weight']} | {f['AUROC']*100:.2f} | {v['metrics']['AUROC']*100:.2f} | {v['metrics']['AP']*100:.2f} | "+' / '.join(str(n[p]['positions'])for p in ['train','val','test'])+' |\n'
text+='\n## Protocol and limits\n\nOriginal Streaming: independent 64-layer Step/Prefix sweeps, per-position L2 normalization; Step observed LBFGS100 with strong-Wolfe and regularizer1e-4. Prefix uses a frozen selected Step teacher, LBFGS100 initialization and 20 AdamW epochs at lr.001/wd.01, batches of64 trajectories, terminal weight30 and alarm-sync coefficient120. Masked VAL AUROC then AP selects each arm; the original exact-tie guard is retained. Selected TEST runs once per arm/domain. Independent acceptance recomputes selection, metrics, IDs, labels, coverage and hashes from saved predictions without model replay.\n\nReference rows use only existing original saved predictions with complete current TEST ID/label identity matched before the same mask is applied. Missing source or mismatched identity stays blank; no reference model replay is performed. Original heads were selected on all-position VAL, whereas the masked heads use masked VAL: this is a combined training-and-selection comparison, not an isolated causal training-mask test. Historical TEST has already been inspected. No universal mechanism or statistical-significance claim.\n\nAt most four GPUs, approved aggregate<=3.56USD/hour, original one-hour hard cutoff and immediate termination on completion. All original and new reusable pooled features remain on the network volume; no source deletion. Only executable source/configuration and aggregate numerical reports are public.\n'
(R/'RESULTS.md').write_text(text,encoding='utf-8');(R/'index.json').write_text(json.dumps(dict(status=status,completed=sorted(accepted),expected_cells=6,results='RESULTS.md',extra_model_replay='WAIVED_BY_DIRECT_HUMAN'),indent=2)+'\n')
for p in [S/'config.json',E/'config.json']:
 v=json.loads(p.read_text());v['status']=status;v['completed']=sorted(accepted);p.write_text(json.dumps(v,indent=2)+'\n')
p=E/'README.md';t=p.read_text();t+='\n## Accepted results\n\n[Results and same-cohort reference](result/RESULTS.md). Status: '+status+'.\n'if'## Accepted results'not in t else'';p.write_text(t,encoding='utf-8')
print(json.dumps(dict(status=status,completed=list(accepted))))
