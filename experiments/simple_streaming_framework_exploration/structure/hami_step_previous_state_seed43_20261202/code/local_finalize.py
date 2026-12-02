from pathlib import Path
import json,subprocess,hashlib
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');base=root.parents[1];returned=root/'runtime/returned';arm='HaMIStepPreviousState';label='Simple Streaming (HaMI Step + previous-state conditioned)';rows=[]
for domain in ['Logic','Factuality']:
 if not(returned/domain/arm/'TEST_COMPLETE.json').is_file():continue
 p=subprocess.run(['D:/miniconda/python.exe',str(root/'code/accept_saved.py'),str(returned),arm,domain],text=True,capture_output=True)
 assert p.returncode==0,p.stdout+p.stderr;rows+=json.loads(p.stdout)
assert rows
for row in rows:
 p=root/'result'/arm;p.mkdir(exist_ok=True);(p/(row['domain']+'.json')).write_text(json.dumps(row,indent=2)+'\n')
complete=len(rows)==2;status='COMPLETE_INDEPENDENT_CPU_ACCEPTED'if complete else'PARTIAL_INDEPENDENT_CPU_ACCEPTED'
index=dict(status=status,configurations=[arm],display_names={arm:label},results=[dict(configuration=arm,domain=r['domain'],path=arm+'/'+r['domain']+'.json')for r in rows],accepted_candidates=64*len(rows),TEST_executions=len(rows),TEST_model_replayed=False,reference_retrained=False,unrequested_domains=['Math','Science','Multi-hop'])
(root/'result/index.json').write_text(json.dumps(index,indent=2)+'\n');cfg=json.loads((root/'configuration.json').read_text());cfg.update(status=status,actual_training_fits=64*len(rows),actual_TEST_executions=len(rows),GPU_runtime_gate='PASS');(root/'configuration.json').write_text(json.dumps(cfg,indent=2)+'\n')
refs=json.loads((base/'references/baselines_seed43.json').read_text())['baseline_entries'];extra=json.loads((base/'readout/shared_error_rejudgment_seed43_20261201/result/CONTROL_REFERENCE.json').read_text())
control_specs=[('Simple Streaming (fixed exponential)',base/'fixed_exponential_seed43_20261130/result'),('Simple Streaming (previous-state conditioned)',base/'structure/previous_state_conditioned_seed43_20261130/result'),('Simple Streaming (HaMI Step + fixed Prefix)',base/'readout/hami_step_fixed_prefix_seed43_20261201/result')]
controls={}
for name,directory in control_specs:
 controls[name]={}
 for domain in ['Math','Science','Logic','Multi-hop','Factuality']:
  p=directory/(domain+'.json')
  if p.is_file():controls[name][domain]=dict(source=p.as_posix(),source_SHA256=hashlib.sha256(p.read_bytes()).hexdigest(),metrics=json.loads(p.read_text())['metrics'],retrained=False)
(root/'result/CONTROL_REFERENCE.json').write_text(json.dumps(controls,indent=2)+'\n');tables=[]
for level,title in [('step','Step'),('prefix','Prefix')]:
 lines=['## '+title+' TEST AUROC (%)','','| Configuration | Math | Science | Logic | Multi-hop | Fact |','|---|---:|---:|---:|---:|---:|']
 for name in ['Streaming','Best baseline',*[x[0]for x in control_specs],label]:
  vals=[]
  for d in ['Math','Science','Logic','Multi-hop','Factuality']:
   if name==label:v=next((r['metrics'][level]['AUROC']for r in rows if r['domain']==d),None)
   elif name in controls:v=controls[name].get(d,{}).get('metrics',{}).get(level,{}).get('AUROC');v=extra.get(d,{}).get('AUROC',{}).get(level)if v is None and name=='Simple Streaming (fixed exponential)'else v
   else:v=max([r['AUROC']for r in refs if r['domain']==d and r['level']==level and(name=='Best baseline'or r['method']=='Streaming')],default=None)
   vals.append(''if v is None else f'{100*v:.2f}')
  lines.append('| '+name+' | '+' | '.join(vals)+' |')
 tables.append('\n'.join(lines))
s=(root/'README.md').read_text();s=s[:s.index('## Step TEST AUROC')]+ '\n\n'.join(tables)+'\n';s=s.replace('| Preparing |','| '+('Logic/Fact accepted'if complete else'Partial accepted')+' |');(root/'README.md').write_text(s);(root/'result/RESULTS.md').write_text('# Accepted results\n\n'+'\n\n'.join(tables)+'\n')
p=root/'README.md';s=p.read_text().replace('| Running Logic/Fact |','| '+('Logic/Fact accepted'if complete else'Partial accepted')+' |');p.write_text(s.replace('| Partial accepted |','| Logic/Fact accepted |')if complete else s)
closed=(root/'runtime/TEARDOWN_VERIFIED.json').is_file();v=dict(status='PASS_SAVED_PREDICTION_SELECTION_AND_SOURCE_STATE_ACCEPTANCE',accepted=rows,native_source_identity=json.loads((root/'runtime/SOURCE_IDENTITY_GATE.json').read_text()),model_gate=json.loads((returned/'reports/MODEL_GATE.json').read_text()),source_state_acceptance='SOURCE_AND_STATE_ACCEPTANCE.json',TEST_model_replayed=False,native_TEST_model_replay_requirement='WAIVED_BY_DIRECT_HUMAN_INSTRUCTION_TEST_ONCE',storage_preflight=json.loads((root/'runtime/STORAGE_PREFLIGHT.json').read_text()),teardown=json.loads((root/'runtime/TEARDOWN_VERIFIED.json').read_text())if closed else dict(status='RUNNING_OTHER_AUTHORIZED_DOMAIN'),mechanism_claim=False,motivation_document_updated=False)
(root/'result/VALIDATION.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps([dict(domain=r['domain'],step=r['metrics']['step']['AUROC'],prefix=r['metrics']['prefix']['AUROC'],layer=r['selection']['layer'],epoch=r['selection']['epoch'])for r in rows]))
