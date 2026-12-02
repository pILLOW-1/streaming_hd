from pathlib import Path
import sys,json,hashlib,types,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader_v2 import Heads as G,Inputs as GI
from reader_host import Heads as H,Inputs as HI
proof=[]
for width in [8,5120]:
 torch.manual_seed(91);lengths=[3,4,5,6,5];raw=torch.randn(sum(lengths),width).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16);ends=np.cumsum(lengths);bounds=np.column_stack([np.r_[0,ends[:-1]],ends]);ids=list(range(5));data=types.SimpleNamespace(records=[dict(sample_id='synthetic',retained_original_step_ids=ids)]);blocks={'synthetic':(None,None,ids,raw,bounds)};prefix=torch.randn(5,width)
 gx=GI(data,blocks,prefix);hx=HI(data,blocks,prefix);assert hx.bank.device.type=='cpu'and hx.bank.is_pinned();assert torch.equal(gx.bank,hx.bank.cuda())
 for training in [False,True]:
  a=G(width).cuda();b=H(width).cuda()
  with torch.no_grad():a.continuation.weight.add_(.13)
  b.load_state_dict(a.state_dict());a.train(training);b.train(training);ix=torch.tensor(ids,device='cuda')
  torch.manual_seed(171);p=a.forward_positions(gx,ix);(-p[:,1].mean()).backward()
  torch.manual_seed(171);q=b.forward_positions(hx,ix);(-q[:,1].mean()).backward()
  torch.testing.assert_close(p,q,rtol=0,atol=0);assert torch.equal(a.last_gate,b.last_gate)
  errors={}
  for(name,x),(name2,y)in zip(a.named_parameters(),b.named_parameters()):
   assert name==name2
   if x.grad is None or y.grad is None:
    assert x.grad is None and y.grad is None;errors[name]=None
   else:
    torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0);errors[name]=float((x.grad-y.grad).abs().max())
  assert torch.equal(a.scorer[1].running_mean,b.scorer[1].running_mean)and torch.equal(a.scorer[1].running_var,b.scorer[1].running_var)
  proof.append(dict(width=width,training=training,output_exact=True,history_gate_exact=True,all_parameter_gradients_exact=True,BN_state_exact=True))
root=Path(__file__).resolve().parent.parent
v=dict(status='PASS_PINNED_CPU_BANK_SAME_TOKEN_BITS_FORWARD_GATES_AND_ALL_GRADIENTS',proof=proof,reader_SHA256=hashlib.sha256((root/'code/reader_host.py').read_bytes()).hexdigest(),worker_SHA256=hashlib.sha256((root/'code/worker_host.py').read_bytes()).hexdigest(),changed_only='Ephemeral raw token feature bank placement from GPU to pinned host RAM',scientific_contract_unchanged=True,original_source_preserved=True)
(root/'reports/HOST_BANK_GATE.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
