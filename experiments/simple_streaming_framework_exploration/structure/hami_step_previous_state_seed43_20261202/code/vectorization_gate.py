from pathlib import Path
import sys,json,hashlib,copy,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader import Heads as Old
from reader_v2 import Heads as New
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
proof=[]
for width in [8,5120]:
 for train in [False,True]:
  torch.manual_seed(91);a=Old(width).cuda();b=New(width).cuda();b.load_state_dict(a.state_dict());a.train(train);b.train(train)
  lengths=[1,2,3,9,10,11,20,35,63,127,511];x=torch.randn(sum(lengths),width,device='cuda');c=torch.randn(len(lengths),width,device='cuda');g=torch.rand(len(lengths),device='cuda');g[0]=0
  torch.manual_seed(171);aa,ab=a.step(x,lengths);pa=a.logp(aa,ab,c,g);la=-(pa[torch.arange(len(g)),torch.arange(len(g),device='cuda')%3]).mean();la.backward()
  torch.manual_seed(171);ba,bb=b.step(x,lengths);pb=b.logp(ba,bb,c,g);lb=-(pb[torch.arange(len(g)),torch.arange(len(g),device='cuda')%3]).mean();lb.backward()
  torch.testing.assert_close(pa,pb,atol=2e-6,rtol=2e-6);errors={}
  for(name,p),(name2,q)in zip(a.named_parameters(),b.named_parameters()):
   assert name==name2;torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5);errors[name]=float((p.grad-q.grad).abs().max())
  assert torch.equal(a.scorer[1].running_mean,b.scorer[1].running_mean)and torch.equal(a.scorer[1].running_var,b.scorer[1].running_var)
  proof.append(dict(width=width,training=train,max_output_error=float((pa-pb).abs().max()),gradient_max_errors=errors,BN_state_exact=True))
root=Path(__file__).resolve().parent.parent
v=dict(status='PASS_VECTORIZED_TOPK_SAME_FORWARD_AND_ALL_PARAMETER_GRADIENTS',proof=proof,old_reader_SHA256=hashlib.sha256((root/'code/reader.py').read_bytes()).hexdigest(),new_reader_SHA256=hashlib.sha256((root/'code/reader_v2.py').read_bytes()).hexdigest(),new_worker_SHA256=hashlib.sha256((root/'code/worker_v2.py').read_bytes()).hexdigest(),scientific_setting_changed=False,existing_fits_restarted=False)
(root/'reports/VECTORIZATION_GATE.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
