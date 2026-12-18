import torch
from pool_v4 import Detector, direct_loss
torch.manual_seed(42)
y=torch.tensor([1.,0,0,0,1,0,0,1,1])
c=torch.tensor([1.,1,0,0,1,0,0,1,1])
z=torch.randn(9,4,requires_grad=True)
splits=(5,3,1)
g=torch.autograd.grad(direct_loss(z,y,c,splits),z)[0]
seen=torch.tensor([0,1,1,1,1,0,0,0,0],dtype=torch.bool)
for j,mask in [(0,seen),(3,~seen)]:
    torch.testing.assert_close(g[:,j],mask*(z[:,j].detach().sigmoid()-y)/9)
assert g[:,1:3].abs().sum()>0
m=Detector(7)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry,m.first)],1))
print('PASS pooling, trajectory resets, strictly previous Prefix routing, detached gradients')
