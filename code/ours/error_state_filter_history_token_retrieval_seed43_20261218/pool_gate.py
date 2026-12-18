import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(9)
x=torch.randn(16,9,requires_grad=True)
z=m.logits(x,[1,5,2,1,7],(3,2))
ref=[]
for a,b,c in [(0,0,1),(0,1,6),(0,6,8),(8,8,9),(8,9,16)]:
    e=torch.linspace(0,3,c-b).softmax(0)@x[b:c]
    ref.append(torch.cat([m.step(e)]+[head(((m.K(x[a:c]).view(-1,2,16)[:,i]@m.Q(e).view(2,16)[i])/4).softmax(0)@x[a:c]) for i,head in enumerate([m.recovery,m.reentry])]))
r=torch.stack(ref)
torch.testing.assert_close(z,r,atol=2e-6,rtol=1e-5)
grad=lambda y:torch.autograd.grad(y.square().sum(),[x,*m.parameters()])
for u,v in zip(grad(z),grad(r)):torch.testing.assert_close(u,v,atol=3e-6,rtol=1e-5)
print('retrieval outputs and gradients OK')
