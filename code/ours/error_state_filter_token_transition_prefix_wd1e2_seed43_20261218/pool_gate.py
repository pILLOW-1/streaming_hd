import torch
from pool_v4 import Detector,corrected,direct_loss
from state_model import torch_filter,marginal_bce
torch.manual_seed(42)
m=Detector(7)
assert sum(p.numel() for p in m.parameters())==31
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
ctx=torch.stack([(.003*torch.arange(len(t))).softmax(0)@t for t in [x[:1],x[:4],x[4:]]])
torch.testing.assert_close(a,torch.cat([m.step(e),m.recovery(ctx),m.reentry(ctx)],1))
with torch.no_grad():m.u.normal_()
b=m.logits(x,[1,3,2],(2,1))
v=torch.stack([torch.linspace(0,3,len(t)).softmax(0)[1:]@t.diff(dim=0).abs() for t in x.split([1,3,2])])
torch.testing.assert_close(b[:,0:1],m.step(e)+v@m.u.T)
torch.testing.assert_close(b[:,1:],a[:,1:])
assert b[0,0]==a[0,0]
y=torch.tensor([0.,1.,0.]);c=torch.tensor([0.,1.,1.])
out=corrected(b,(2,1))
torch.testing.assert_close(direct_loss(b,y,c,(2,1)),marginal_bce(out[:,:2],y,c))
assert torch.autograd.grad(out[:,1].sum(),m.u,retain_graph=True)[0].abs().sum()==0
assert torch.autograd.grad(direct_loss(b,y,c,(2,1)),m.u)[0].abs().sum()>0
print('PASS adjacent differences, zero initialization, prefix reset, BCE, stop gradient')
