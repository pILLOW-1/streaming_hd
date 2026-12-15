import json,hashlib
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
raw=read('runtime/Science.json')
old=read('../science_action_inputs_seed43_20261214/runtime/Science.json')
assert raw['results']['WD']==old['results']['WD'] and old['val']==raw['val']==39445
assert [v[0] for v in raw['events']]==old['events']
for name,h in read('runtime/control/STAGED.json').items():
 assert hashlib.sha256(Path('code',name).read_bytes()).hexdigest()==h
assert set(raw['best'])==set(read('code/config.json')['arms'])
assert len(set(row['sha'] for row in raw['best'].values()))==6
raw['results']['WD']['step']=old['step']
dst=Path('result');dst.mkdir(exist_ok=True)
for name,v in raw['results'].items():
 for metric in ('repair','reentry','overall','step','pre','post'):
  if metric in v:assert 0<=v[metric]<=100
 if name in raw['best']:
  assert all(0<=m[0]<=100 and m[1]>0 for m in v['matched'])
  assert raw['best'][name]['epoch']<=raw['best'][name]['trained']<=100
raw['status']='TRAIN_VAL_DIAGNOSTIC_ONLY'
raw['split']=43
raw['seed']=42
raw['history']='Ordered retained_original_step_ids. No gold input.'
raw['rates_note']='WD re-entry inverted from saved marginals, setting zero where previous recovered mass times (1-q) <= 1e-9. Other event scores read directly.'
raw.pop('identity',None)
(dst/'index.json').write_text(json.dumps(raw,indent=2)+'\n')
lines=['# Transition shaping on Qwen Science, layer 47','', 'TRAIN / VAL diagnostic only. No TEST. Scores are AUROC (%). WD is the archived reference. E0 through E3 only detect events. E4ctrl and E4 fit all three heads from scratch.','']
for k in ['step','overall','pre','post']:
 lines+=['## '+dict(step='Step',overall='Prefix',pre='Prefix A_pre',post='Prefix A_post')[k],'','| Arm | Science |','|---|---:|']
 for arm,v in raw['results'].items():
  lines.append('| '+arm+' | '+(format(v[k],'.3f') if k in v else '')+' |')
 lines+=['']
lines+=['## Event discrimination','','| Arm | Epoch | Correction TRAIN | VAL | Matched VAL | Re-entry TRAIN | VAL | Matched VAL |','|---|---:|---:|---:|---:|---:|---:|---:|']
for arm,v in raw['results'].items():
 row=[arm,str(raw['best'].get(arm,{}).get('epoch',''))]
 for i,name in enumerate(['repair','reentry']):
  row+=[format(v['train'][i],'.2f') if 'train' in v else '',format(v[name],'.2f'),format(v['matched'][i][0],'.2f') if 'matched' in v else '']
 lines+=['| '+' | '.join(row)+' |']
lines+=['',raw['rates_note'],'','Matched VAL counts only pairs in the same log2 bins of previous Prefix run length, current step index and retained token count. Pairs are weighted equally. Gold history defines evaluation groups only. Correction is evaluated after an unresolved step and re-entry after recovery, both restricted to Step 0. Pre and post use all Prefix positives against negatives before and after first error respectively.','', 'Each arm was checked from saved validation predictions for original position and label coverage. Event AUROC was independently checked by rank counting. Joint Prefix scores were reconstructed from event rates and Step scores.']
(dst/'README.md').write_text('\n'.join(lines)+'\n')
p=Path('README.md');p.write_text(p.read_text().replace('| Prepared |','| [TRAIN and VAL diagnostic complete](result/README.md). No TEST |'))
print('\n'.join(lines[-14:]))
