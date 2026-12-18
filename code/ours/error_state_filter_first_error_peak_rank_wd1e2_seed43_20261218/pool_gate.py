import torch
from pool_v4 import Detector,corrected,peak_loss,direct_loss
from state_model import torch_filter,marginal_bce
torch.manual_seed(42)
m=Detector(7)
assert sum(p.numel() for p in m.parameters())==24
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
want=torch.nn.functional.softplus(torch.tensor([1.,-1.],dtype=torch.double)).mean()
torch.testing.assert_close(peak_loss(z,c,splits),want)
loss=direct_loss(z,y,c,splits)
base=marginal_bce(o[:,:2],y,c)
torch.testing.assert_close(loss,base+want)
delta=torch.autograd.grad(loss-base,z)[0]
assert not delta[:,1:].count_nonzero()
assert delta[:,0].nonzero().flatten().tolist()==[1,2,9,10]
assert delta[1,0]>0 and delta[2,0]<0
assert peak_loss(z,1-c*0,splits)==peak_loss(z,c*0,splits)==0
assert torch.autograd.grad(corrected(z,splits)[:,1].sum(),z)[0][:,0].abs().sum()==0
print('PASS pooling, neutral inference, first-only peak, empty eligibility, trajectory averaging, gradient isolation')
