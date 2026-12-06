"""Numerical comparison from accepted saved records only; no model replay."""
from pathlib import Path
import json
w=next(p for p in Path(__file__).resolve().parents if (p/'MEMORY.md').exists());base=w/'experiments/simple_streaming_framework_exploration';exp=base/'readout/fixed_exponential_trajectory_batch_seed43_20261206';old=base/'fixed_exponential_seed43_20261130/result';causal=base/'readout/causal_token_encoder_seed43_20261206/result';history=json.loads((old/'history_diagnostics.json').read_text())['domains'];rows=[]
for domain in ['Logic','Factuality','Science']:
 p=exp/'result'/(domain+'.json')
 if not p.exists():continue
 current=json.loads(p.read_text());other=json.loads((causal/(domain+'.json')).read_text());reference=json.loads((old/(domain+'.json')).read_text()) if (old/(domain+'.json')).exists() else None
 for level in ['step','prefix']:
  def record(v):return dict(AUROC=v['metrics'][level]['AUROC'],**{k:v['decomposition'][level][k] for k in ['A_pre','A_post','r']})
  now=record(current);seq=record(other);prev=None
  if reference:prev=dict(AUROC=reference['metrics'][level]['AUROC'],**{k:history[domain][level][k] for k in ['A_pre','A_post']})
  rows.append(dict(domain=domain,level=level,trajectory_batch=now,position_batch=prev,causal_encoder_trajectory_batch=seq,delta_trajectory_minus_position=None if prev is None else {k:now[k]-prev[k] for k in ['AUROC','A_pre','A_post']},delta_causal_minus_matched_linear={k:seq[k]-now[k] for k in ['AUROC','A_pre','A_post']}))
v=dict(status='SAVED_ACCEPTED_RECORD_COMPARISON',rows=rows,limits=['single seed','batch policy changes both grouping and update count','Science position-batch reference unavailable','no new model inference']);(exp/'result/matched_comparison.json').write_text(json.dumps(v,indent=2));print(json.dumps(dict(rows=len(rows))))
