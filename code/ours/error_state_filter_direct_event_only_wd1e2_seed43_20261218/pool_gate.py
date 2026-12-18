import torch
from pool_v4 import Detector, direct_loss,risk_masks
torch.manual_seed(42)
y=torch.tensor([1.,0,0,0,1,0,0,0,1])
c=torch.tensor([1.,1,0,0,1,0,0,1,1])
u,r=risk_masks(y,c,[0,5,8,9])
assert u.tolist()==[0,1,1,0,0,0,0,0,0] and r.tolist()==[0,0,0,1,0,0,0,0,0]
y[4]=0
u,r=risk_masks(y,c,[0,5,8,9])
assert r[4]==1
z=torch.randn(9,3,requires_grad=True)
b=torch.nn.functional.binary_cross_entropy_with_logits
ref=(b(z[:,0],y,reduction='sum')+b(z[1:3,1],1-c[1:3],reduction='sum')+b(z[3:5,2],c[3:5],reduction='sum'))/9
loss=direct_loss(z,y,c,u,r)
torch.testing.assert_close(ref,loss)
torch.testing.assert_close(torch.autograd.grad(ref,z)[0],torch.autograd.grad(loss,z)[0])
m=Detector(7)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry)],1))
print('PASS pooling, resets, risk masks, event loss and gradients')
