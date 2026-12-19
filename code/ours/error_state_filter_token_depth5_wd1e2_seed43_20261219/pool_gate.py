import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(32).cuda()
x=torch.randn(5,14,32,device='cuda',dtype=torch.bfloat16)
z=m.logits(x,[3,1,10],(2,1))
ref=[]
for t in x.split([3,1,10],1):
    h=m.block(m.proj(t.float()).transpose(0,1)+m.pos)[:,-1]
    e=torch.linspace(0,3,len(h),device='cuda').softmax(0)@h
    ref.append(torch.cat([head(e) for head in (m.step,m.recovery,m.reentry)]))
torch.testing.assert_close(z,torch.stack(ref),atol=.016,rtol=.016)
z.sum().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
m.eval()
with torch.inference_mode():
    y=x.clone();y[:,4:]=0
    torch.testing.assert_close(m.logits(y,[3,1,10],(2,1))[:2],m.logits(x,[3,1,10],(2,1))[:2])
print('PASS depth pooling, finite gradients and isolation',flush=True)
