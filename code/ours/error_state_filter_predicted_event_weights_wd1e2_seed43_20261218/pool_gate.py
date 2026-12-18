import torch
from pool_v4 import Detector, direct_loss,event_weights
torch.manual_seed(42)
y=torch.tensor([1.,0,0,0,1,0,0,1,1])
c=torch.tensor([1.,1,0,0,1,0,0,1,1])
z=torch.randn(9,3,requires_grad=True)
splits=(5,3,1)
w=event_weights(z,splits)
assert not w.requires_grad and w[4].min()>0 and not w[[0,5,8]].any()
ref=[]
for a in z.detach().sigmoid().split(splits):
    p=r=torch.tensor(0.)
    for q,rho,eta in a:
        ref.append(torch.stack([(1-q)*p,(1-q)*r]))
        p,r=q+(1-q)*(p*(1-rho)+r*eta),(1-q)*(p*rho+r*(1-eta))
torch.testing.assert_close(w,torch.stack(ref))
loss=direct_loss(z,y,c,splits)
g=torch.autograd.grad(loss,z)[0]
target=torch.stack((y,1-c,c),1)
torch.testing.assert_close(g,(z.detach().sigmoid()-target)*torch.cat([torch.ones(9,1),w],1)/9)
m=Detector(7)
x=torch.randn(6,7)
a=m.logits(x,[1,3,2],(2,1))
e=torch.stack([torch.linspace(0,3,len(t)).softmax(0)@t for t in x.split([1,3,2])])
torch.testing.assert_close(a,torch.cat([h(e)for h in (m.step,m.recovery,m.reentry)],1))
print('PASS pooling, trajectory resets, predicted weights including Step=1, detached gradients')
