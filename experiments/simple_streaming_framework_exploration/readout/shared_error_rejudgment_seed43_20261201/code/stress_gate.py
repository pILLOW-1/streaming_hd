"""Synthetic multi-query and long-prefix attention plus recovery-mask checks; no real inference."""
import torch,json,copy,hashlib,importlib.util
from pathlib import Path
from reader import CandidateAttention,reference
torch.set_num_threads(1);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;results=[]
for tokens,queries in [(257,137),(12001,3)]:
 q=torch.randn(queries,16,device='cuda',requires_grad=True);kv=torch.randn(tokens,17,device='cuda',requires_grad=True)
 ends=torch.linspace(1,tokens,queries,device='cuda').long();ranges=torch.stack([torch.zeros_like(ends),ends],1).contiguous();tq=torch.tensor([[0,queries]]*tokens,device='cuda')
 qr=q.detach().clone().requires_grad_();kr=kv.detach().clone().requires_grad_();a=CandidateAttention.apply(q,kv,ranges,tq);b=reference(qr,kr,ranges)
 assert torch.allclose(a,b,atol=3e-5,rtol=3e-5)
 g=torch.randn_like(a);a.backward(g);b.backward(g)
 assert torch.allclose(q.grad,qr.grad,atol=2e-5,rtol=5e-4)
 assert torch.allclose(kv.grad,kr.grad,atol=2e-5,rtol=5e-4)
 results.append({'tokens':tokens,'queries':queries,'output_max_abs_error':float((a-b).abs().max().detach()),'query_gradient_max_abs_error':float((q.grad-qr.grad).abs().max()),'key_value_gradient_max_abs_error':float((kv.grad-kr.grad).abs().max())})
spec=importlib.util.spec_from_file_location('checked_worker',HERE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
net=m.Heads(8).cuda();bank=torch.randn(31,8,device='cuda').bfloat16();tokens=torch.arange(31,device='cuda');qs=torch.tensor([2,2,7,12,19,29],device='cuda');ranges=torch.tensor([[0,3],[0,13],[0,13],[0,13],[13,31],[13,31]],device='cuda');tq=torch.tensor([[0,4]]*13+[[4,6]]*18,device='cuda');lengths=torch.tensor([1,3,2],device='cuda');own=torch.tensor([0,3,5],device='cuda');current=torch.tensor([2,12,29],device='cuda');order=torch.tensor([2,0,1],device='cuda')
net.from_packed((bank,tokens,qs,ranges,tq,lengths,own,current,order),True)
a=reference(net.query(bank[qs].float()),torch.cat([net.key(bank[tokens].float()),net.value(bank[tokens].float())-net.value.bias],1),ranges)+net.value.bias
expected=torch.stack([torch.nn.functional.softplus(a[4]),a.sum()*0,(torch.nn.functional.softplus(a[1])+torch.nn.functional.softplus(a[2]))/2])
assert torch.allclose(net.last_rec,expected,atol=2e-6)
assert torch.equal(net.last_has_history,torch.tensor([True,False,True],device='cuda'))
v={'status':'PASS_SYNTHETIC_LONG_PREFIX_MULTI_QUERY_AND_RECOVERY_MASK','cases':results,'independent_recovery_mask_and_per_history_normalization':True,'empty_eligible_batch_rule':0,'no_backbone_or_detector_data_inference':True,'reader_SHA256':hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()};(ROOT/'reports/STRESS_GATE.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
