import torch
from pool_v4 import Detector,direct_loss,corrected,reference
from state_model import marginal_bce
torch.manual_seed(42)
m=Detector(7)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry,m.evidence)],1))
assert not a[:,3:].count_nonzero()
from state_model import torch_filter
z=torch.randn(24,5,dtype=torch.double,requires_grad=True)
splits=(6,1,17)
v=corrected(z,splits)
ref=reference(z,splits)
torch.testing.assert_close(v,ref)
g=torch.randn_like(v)
grad=lambda t:torch.autograd.grad(t,z,g,retain_graph=True)[0]
torch.testing.assert_close(grad(v),grad(ref))
assert grad(v)[:,3:].abs().sum()>0
assert torch.autograd.grad(v[:,1].sum(),z)[0][:,0].abs().sum()==0
z0=z.detach().clone()
z0[:,3:]=0
torch.testing.assert_close(corrected(z0,splits),torch_filter(z0[:,:3],splits))
assert (v[:,1]>=v[:,0]).all()
print('PASS pooling, revision, gradients, stop gradient, trajectory reset and neutral equivalence')
