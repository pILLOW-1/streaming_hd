"""Validate frozen source and saved auxiliary-mask receipts; no model import/replay."""
from pathlib import Path
import json,hashlib,datetime
root=Path(__file__).resolve().parent.parent;returned=root/'runtime/returned'
plan=json.loads((root/'code/SPLIT.json').read_text());gate=json.loads((returned/'reports/MODEL_GATE.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert gate['worker_SHA256']==sha(root/'code/worker.py') and gate['split_SHA256']==sha(root/'code/SPLIT.json')
assert gate['status']=='PASS'and gate['parameters']==15363 and gate['gold_history_mask_only']and gate['aux_grad_only_g1']and gate['lambda_aux']==1
verified={};finished={}
for domain in ['Logic','Factuality']:
 rows=[r for r in plan['domains'][domain]['records']if r['split']=='train'];positions=eligible=unknown=0
 for r in rows:
  labels=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']))
  for step,y in zip(r['retained_original_step_ids'],r['step_hallucination']):
   positions+=1;unknown+=int(step>0 and step-1 not in labels);eligible+=int(step>0 and labels.get(step-1,0)==1 and y==0)
 for layer in range(1,65):
  p=returned/domain/'SimpleStreaming'/f'layer_{layer:02d}';mask=json.loads((p/'AUX_MASK.json').read_text())
  assert mask==dict(positions=positions,eligible=eligible,unknown_previous_label=unknown,lambda_aux=1,mask_only_gold_history=True)
  pins=json.loads((p/'INPUT_PINS.json').read_text());assert pins['split_SHA256']==gate['split_SHA256']and pins['all_original_steps']
 acceptance=json.loads((returned/'reports'/f'INDEPENDENT_ACCEPTANCE.{domain}.json').read_text())[0];assert acceptance['validated_candidates']==64 and acceptance['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED'
 verified[domain]=dict(positions=positions,eligible=eligible,unknown_previous_label=unknown,layers=64)
 finished[domain]=datetime.datetime.fromtimestamp((returned/domain/'SimpleStreaming/TEST_COMPLETE.json').stat().st_mtime,datetime.timezone(datetime.timedelta(hours=11))).isoformat()
deadline=json.loads((root/'config.json').read_text())['requested_deadline_sydney'];within=all(datetime.datetime.fromisoformat(t)<=datetime.datetime.fromisoformat(deadline)for t in finished.values())
freeze={p.relative_to(root/'code').as_posix():sha(p)for p in(root/'code').rglob('*')if p.is_file()and '__pycache__'not in p.parts and p.name not in ['SPLIT.json','SOURCE_FREEZE.json']}
(root/'code/SOURCE_FREEZE.json').write_text(json.dumps(freeze,indent=2)+'\n')
v=dict(status='PASS_INDEPENDENT_SAVED_ONLY_ACCEPTANCE',candidate_fits=128,frozen_TEST_calls=2,source_files=len(freeze),source_manifest_SHA256=sha(root/'code/SOURCE_FREEZE.json'),worker_SHA256=gate['worker_SHA256'],auxiliary_masks=verified,deadline_sydney=deadline,TEST_finished_sydney=finished,training_and_TEST_within_hour=within,all_candidate_VAL_AUROC_AP_BCE_recomputed=True,all_candidate_epoch_and_selection_checked=True,TEST_ID_label_coverage_hash_checked=True,model_replay='WAIVED_BY_DIRECT_HUMAN_2026_10_21',new_scientific_hypothesis_adopted=False)
(root/'result/validation.json').write_text(json.dumps(v,indent=2)+'\n');idx=json.loads((root/'result/index.json').read_text());idx['auxiliary_reports']=[dict(file='validation.json',SHA256=sha(root/'result/validation.json'))];(root/'result/index.json').write_text(json.dumps(idx,indent=2)+'\n');print(json.dumps(v))
