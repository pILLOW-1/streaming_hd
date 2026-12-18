import torch
from pool_v4 import Detector,direct_loss,corrected,original,distribution
from state_model import marginal_bce
torch.manual_seed(42)
m=Detector(7)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry,m.evidence)],1))
assert not a[:,3].count_nonzero()
y=torch.tensor([1.,0,0,0,1,0,0,1,1])
c=torch.tensor([1.,1,0,0,1,0,0,1,1])
z=torch.randn(9,4,requires_grad=True)
splits=(5,3,1)
out=original(z,splits)
g=torch.autograd.grad(direct_loss(z,y,c,splits),z)[0]
ref=torch.autograd.grad(marginal_bce(out[:,:2],y,c),z)[0]
torch.testing.assert_close(g[:,:3],ref[:,:3])
v=distribution(out,z[:,3])
target=(1-y)*c
torch.testing.assert_close(g[:,3],((v[:,1]-target)/len(y)).float())
for value in [0.,1.,-1.,1000.,-1000.]:
    u=z.detach().clone()
    u[:,3]=value
    a=corrected(u,splits)
    torch.testing.assert_close(a[:,2:6],out.double())
    assert torch.isfinite(a).all() and (a[:,0]<=a[:,1]).all()
    if not value:torch.testing.assert_close(a[:,:2],out[:,:2].double())
    assert ((a[:,0]-a[:,2])*value<=1e-9).all() and ((a[:,1]-a[:,3])*value>=-1e-9).all()
print("PASS pooling, isolation, structural zeros, direction and unmodified recurrence")
