import torch
from pool_v4 import Detector,corrected,direct_loss
from state_model import torch_filter,marginal_bce
torch.manual_seed(42)
m=Detector(7)
assert sum(p.numel() for p in m.parameters())==24+128*11
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry)],1))
with torch.no_grad():
    m.delta.weight.normal_()
b=m.logits(x,[1,3,2],(2,1))
h=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@m.projection(t).relu() for t in x.split([1,3,2])])
gap=h-m.projection(e).relu()
assert gap.min()>-1e-5 and gap.max()>.001
torch.testing.assert_close(b,a+m.delta(gap))
b.square().sum().backward()
assert m.projection.weight.grad.norm()>0 and m.delta.weight.grad.norm()>0
torch.testing.assert_close(b[0],a[0])
z=torch.randn(12,3,dtype=torch.double,requires_grad=True)
z.data[:,0]=torch.tensor([1,3,2,8,0,7,1,2,4,2,3,6])
c=torch.tensor([0,0,1,1,0,0,0,0,0,0,1,0])
y=c.clone(); y[3]=0
splits=(4,2,3,3)
o=corrected(z,splits)
ref=marginal_bce(torch_filter(z,splits)[:,:2],y,c)
loss=direct_loss(z,y,c,splits)
torch.testing.assert_close(loss,ref)
torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.autograd.grad(ref,z)[0])
print("Jensen128 forward and loss gradient PASS")
