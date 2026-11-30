#!/usr/bin/env python3
"""Frozen conditioned worker; all-step-compatible MH input/environment adapter."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,torch
W=Path(__file__).resolve().parent;C=json.loads((W/'CONFIG.json').read_text());R=Path(C['run']);sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(C['source_worker'])==C['source_worker_SHA256'] and sha(C['split'])==C['split_SHA256'] and sha(C['fixed_loader'])==C['fixed_loader_SHA256']
text=Path(C['source_worker']).read_text();old="BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')";assert text.count(old)==1;text=text.replace(old,'BASE=Path('+repr(str(Path(C['original_worker']).parent))+')')
ns={'__name__':'conditioned_frozen','__file__':C['source_worker']};exec(compile(text,C['source_worker'],'exec'),ns);m=ns['m'];ns['ROOT']=R/'checkpoints';ns['HERE']=Path(C['split']).parent;m.HERE=Path(C['split']).parent;m.ROOT=R/'checkpoints'
spec=importlib.util.spec_from_file_location('fixed_raw_transport',C['fixed_loader']);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);reader.R=R
history=json.loads((R/'reports/NATIVE_HISTORY_GATE.json').read_text());plan=json.loads(Path(C['split']).read_text())
def features(domain,parts,layer):
 gate=next(v for v in history['domains'] if v['domain']==domain);assert gate['masked_history_steps']==0,'Missing historical readouts block this reader'
 data={part:m.Dataset(domain,part) for part in parts};result={}
 for part,d in data.items():
  for row in d.records:assert row['retained_original_step_ids']==list(range(len(row['retained_original_step_ids'])))
  e,c,_,_=reader.features(d,layer,'cuda');lengths=torch.tensor([len(row['retained_original_step_ids']) for row in d.records],device='cuda');starts=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),lengths.cumsum(0)[:-1]));pos=torch.arange(len(d.keys),device='cuda');assert int(lengths.sum())==len(d.keys)
  result[part]=(e,c,pos,starts,lengths)
 return data,result,[dict(all_original_steps=True,missing_history=0,source_manifest_SHA256=C['source'][domain]['manifest_SHA256'],source_reader_SHA256=C['fixed_loader_SHA256'],native_history_gate_SHA256=sha(R/'reports/NATIVE_HISTORY_GATE.json'))]
ns['features']=features
if __name__=='__main__':
 action=sys.argv[1]
 if action=='gate':
  (R/'checkpoints/reports').mkdir(parents=True,exist_ok=True)
  ns['gate']()
  # No epoch cache: changed current parameters must immediately change rollout.
  net=ns['Heads']().cuda();torch.manual_seed(42);e=torch.randn(7,5120,device='cuda');c=torch.randn_like(e);x=(e,c,torch.arange(7,device='cuda'),torch.tensor([0,3],device='cuda'),torch.tensor([3,4],device='cuda'));before=net.gates(x).clone()
  with torch.no_grad():net.continuation.bias.add_(1)
  after=net.gates(x);assert not torch.equal(before,after);batch=torch.tensor([1,5],device='cuda');manual=net.logp(e[batch],c[batch],after[batch]);assert torch.equal(manual,net.forward_positions(x,batch))
  source=R/'checkpoints/reports/MODEL_GATE.json';v=json.loads(source.read_text());v.update(current_parameter_update_gate=True,supervised_position_minibatches=True,adapter_SHA256=sha(__file__));(R/'reports/MODEL_GATE.json').write_text(json.dumps(v,indent=2)+'\n')
 elif action=='fit':ns['fit'](sys.argv[2],int(sys.argv[3]))
 elif action=='finalize':ns['finalize'](sys.argv[2])
 else:raise ValueError(action)
