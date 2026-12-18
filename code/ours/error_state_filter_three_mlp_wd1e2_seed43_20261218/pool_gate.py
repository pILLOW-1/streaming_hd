import torch
from pool_v4 import Detector,corrected,direct_loss
from state_model import torch_filter,marginal_bce
torch.manual_seed(42)
m=Detector(7)
assert sum(p.numel() for p in m.parameters())==3*(8*512+513)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry)],1))
z=torch.randn(12,3,dtype=torch.double,requires_grad=True)
z.data[:,0]=torch.tensor([1,3,2,8,0,7,1,2,4,2,3,6])
c=torch.tensor([0,0,1,1,1,0,0,0,0,0,1,0])
y=c.clone(); y[3]=0
splits=(4,2,3,3)
o=corrected(z,splits)
torch.testing.assert_close(o,torch_filter(z,splits))
assert len(set(p.data_ptr() for p in m.parameters()))==12
torch.testing.assert_close(direct_loss(z,y,c,splits),torch.nn.functional.binary_cross_entropy(o[:,:2],torch.stack([y,c],1).double(),reduction='sum')/len(y))
grad=torch.autograd.grad(corrected(a,(2,1))[:,1].sum(),a)[0]
assert grad[:,0].abs().max()==0 and grad[:,1:].abs().max()>0
print('PASS independent MLPs, pooling, original loss, recurrence and isolation')
