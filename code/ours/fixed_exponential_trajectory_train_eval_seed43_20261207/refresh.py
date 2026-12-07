"""Refresh aggregate-only report from independently accepted TRAIN receipts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=next(p for p in HERE.parents if (p/'MEMORY.md').exists())
OLD=WORK/'experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_batch_seed43_20261206'
DOMAINS=['Math','Science','Logic','Multi-hop','Factuality']
extension=json.loads((WORK/'tmp/FIXED_TRAJ_CETUS_PUBLIC_COMPLETION_20261206.json').read_text())['results']
refs={d:json.loads((OLD/'result'/(d+'.json')).read_text()) if d not in extension else extension[d] for d in DOMAINS}
rows={p.stem:json.loads(p.read_text()) for p in (HERE/'result').glob('*.json') if p.stem in DOMAINS}
assert all(r['status']=='INDEPENDENT_TRAIN_METRICS_ACCEPTED' for r in rows.values())
text='''# Fixed exponential (trajectory batch): selected-checkpoint TRAIN evaluation

Measure the TRAIN/VAL/TEST gap using the previously accepted checkpoints. New inference is restricted to TRAIN. VAL and TEST values below are copied from original accepted records; neither split is replayed.

|Configuration|Model|Domains|Status|
|---|---|---|---|
|Fixed exponential (trajectory batch), frozen joint-VAL checkpoint|Qwen|Math, Science, Logic, Multi-hop, Factuality|{status}|

|Training / evaluation parameter|Value|
|---|---|
|New training updates|0|
|Selection|Original joint-VAL layer and epoch; no reselection|
|Features|Original FP32 e_t/c_t, unchanged fixed exponential pooling; no normalization/PCA|
|New inference|TRAIN only; CPU FP32 for Logic, Factuality, Science|
|New VAL / TEST inference|0 / 0|
|Acceptance|Checkpoint SHA256; original TRAIN IDs/labels/order; unique complete coverage; independent saved-only rank AUROC|
|Temporary RunPod budget|One CPU, at most 1 hour / USD 0.50; observed USD 0.26/hour; delete immediately after return|

AUROC (%). Each entry uses its domain's selected checkpoint. Blank TRAIN cells are pending, not zero. These are overall AUROCs on the original splits, not A_post. CPU inference retains FP32 and the original architecture; cross-device bitwise identity is not claimed.

'''.format(status='COMPLETE' if len(rows)==5 else 'PARTIAL; accepted '+', '.join(rows))
for level in ['step','prefix']:
 text+='## '+level.title()+' AUROC\n\n|Configuration / split|'+'|'.join(DOMAINS)+'|\n|---|'+'---:|'*5+'\n'
 for split in ['TRAIN','VAL','TEST']:
  vals=[]
  for d in DOMAINS:
   v=rows[d]['AUROC'][level] if split=='TRAIN' and d in rows else (None if split=='TRAIN' else refs[d]['selection']['metrics'][level+'_AUROC'] if split=='VAL' else refs[d]['metrics'][level]['AUROC'])
   vals.append('' if v is None else '%.2f'%(100*v))
  text+='|Fixed exponential (trajectory batch) / '+split+'|'+'|'.join(vals)+'|\n'
 text+='\n'
text+='## Frozen selection\n\n|Domain|Layer|Epoch|\n|---|---:|---:|\n'
for d in DOMAINS:text+='|'+d+'|'+str(refs[d]['selection']['layer'])+'|'+str(refs[d]['selection']['epoch'])+'|\n'
text+='\nTRAIN predictions, raw features and weights remain private. Only aggregate accepted metrics, protocol and executable source are published. TRAIN inference assesses the selected model in-sample; these gaps alone do not establish a causal failure mechanism.\n'
(HERE/'README.md').write_text(text,encoding='utf-8')
(HERE/'result/index.json').write_text(json.dumps(dict(status='COMPLETE' if len(rows)==5 else 'PARTIAL',completed_domains=list(rows),pending_domains=[d for d in DOMAINS if d not in rows],new_VAL_inference=0,new_TEST_inference=0,results=[dict(domain=d,path=d+'.json') for d in rows]),indent=2)+'\n')
print(json.dumps({d:r['AUROC'] for d,r in rows.items()}))
