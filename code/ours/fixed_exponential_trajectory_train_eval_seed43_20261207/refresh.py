"""Portable aggregate report; reads only accepted public JSON, no model/data IO."""
import json
from pathlib import Path
REPO=Path(__file__).resolve().parents[3]
HERE=REPO/'experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_train_eval_seed43_20261207'
OLD=REPO/'experiments/simple_streaming_framework_exploration/readout/fixed_exponential_trajectory_batch_seed43_20261206'
DOMAINS=['Math','Science','Logic','Multi-hop','Factuality']
rd=lambda p:json.loads(p.read_text())
refs={d:rd((OLD/'extensions/cetus_math_multihop_20261206/result'if d in ['Math','Multi-hop']else OLD/'result')/(d+'.json'))for d in DOMAINS}
rows={d:rd(HERE/'result'/(d+'.json'))for d in DOMAINS if(HERE/'result'/(d+'.json')).exists()}
for domain,r in rows.items():
 assert r['status']=='INDEPENDENT_TRAIN_METRICS_ACCEPTED'and r['split']=='train';s=refs[domain]['selection'];assert(r['layer'],r['epoch'],r['checkpoint_sha256'])==(s['layer'],s['epoch'],s['checkpoint_sha256']);assert r['training_updates']==r['VAL_inference']==r['TEST_inference']==r['new_backbone_forward']==0
 assert all(abs(r['AUROC'][level]-r['independent_rank_AUROC'][level])<1e-12 for level in ['step','prefix'])
status='COMPLETE'if len(rows)==5 else'PARTIAL'
text=f"""# Fixed exponential (trajectory batch): selected-checkpoint TRAIN evaluation

Measure the TRAIN/VAL/TEST gap using the previously accepted checkpoints. New inference is restricted to TRAIN. VAL and TEST values below are copied from the original accepted records; neither split is replayed.

|Configuration|Model|Domains|Status|
|---|---|---|---|
|Fixed exponential (trajectory batch), frozen joint-VAL checkpoint|Qwen|Math, Science, Logic, Multi-hop, Factuality|{status}|

|Training / evaluation parameter|Value|
|---|---|
|New training updates|0|
|Selection|Original joint-VAL layer and epoch; no reselection|
|Features|Original unnormalized FP32 Step exponential3 / Prefix exponential0.003 pools; no normalization or PCA|
|New inference|TRAIN only; CPU FP32;2048-position batches for Logic/Factuality/Science,4096 for Math/Multi-hop|
|New VAL / TEST inference|0 / 0|
|Acceptance|Unchanged checkpoint SHA256; canonical TRAIN IDs/labels/order; unique complete coverage; independent saved-only rank AUROC|
|Metric precision|Original FP32 scores; independent rank sums accumulated in float64|
|Execution|Cetus CPU for Math/Multi-hop; temporary RunPod CPU for Logic/Factuality/Science; completed CPU resources closed|

AUROC (%), same selected checkpoint for every split within a domain. These are overall AUROCs, not A_post. CPU inference retains the original FP32 architecture; cross-device bitwise identity is not claimed. TRAIN is an in-sample metric, while VAL was used for selection. No threshold is needed for AUROC.

"""
summary={}
for level in ['step','prefix']:
 text+='## '+level.title()+' AUROC\n\n|Configuration / split|'+'|'.join(DOMAINS)+'|\n|---|'+'---:|'*5+'\n'
 summary[level]={}
 for split in ['TRAIN','VAL','TEST']:
  vals=[];summary[level][split]={}
  for d in DOMAINS:
   value=rows[d]['AUROC'][level]if split=='TRAIN'and d in rows else(None if split=='TRAIN'else refs[d]['selection']['metrics'][level+'_AUROC']if split=='VAL'else refs[d]['metrics'][level]['AUROC']);summary[level][split][d]=value;vals.append(''if value is None else f'{100*value:.4f}')
  text+='|Fixed exponential (trajectory batch) / '+split+'|'+'|'.join(vals)+'|\n'
 text+='\n'
text+='## Frozen selection\n\n|Domain|Layer|Epoch|\n|---|---:|---:|\n'
for d in DOMAINS:text+=f"|{d}|{refs[d]['selection']['layer']}|{refs[d]['selection']['epoch']}|\n"
text+='\nTRAIN predictions, raw features and weights remain private and retained. Only accepted aggregate metrics, protocol and executable source are public. TRAIN gaps alone do not establish a causal failure mechanism. The Math/Multi-hop supplementary records are also preserved in the [original Cetus extension](../fixed_exponential_trajectory_batch_seed43_20261206/extensions/cetus_math_multihop_20261206/train_metrics/README.md).\n'
(HERE/'README.md').write_text(text)
(HERE/'result/index.json').write_text(json.dumps(dict(status=status,completed_domains=list(rows),pending_domains=[d for d in DOMAINS if d not in rows],new_training_updates=0,new_VAL_inference=0,new_TEST_inference=0,results=[dict(domain=d,path=d+'.json')for d in rows],summary_AUROC=summary),indent=2)+'\n')
print('Public aggregate source identities and TRAIN/VAL/TEST summary verified.')
