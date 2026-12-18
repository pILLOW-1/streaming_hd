import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(5120).to('cuda' if torch.cuda.is_available() else 'cpu')
assert m.att.count_nonzero()==0 and sum(p.numel() for p in m.parameters())==30723
for std in (0.,.012):
 with torch.no_grad():m.att.normal_(0,std)
 x=torch.randn(25,5120,device=m.att.device).bfloat16().float()
 lens=[1,3,19,2]
 z=m.logits(x,lens)
 ref=torch.stack([torch.cat([h((t@a).softmax(0)@t) for a,h in zip(m.att,[m.step,m.recovery,m.reentry])]) for t in x.split(lens)])
 torch.testing.assert_close(z,ref,atol=2e-5,rtol=2e-5)
 for p,q in zip(*[torch.autograd.grad(t.square().sum(),tuple(m.parameters())) for t in (z,ref)]):torch.testing.assert_close(p,q,atol=5e-5,rtol=5e-5)
print('PASS: independent forward and gradients')
