import torch
from pool_v4 import Detector,corrected,direct_loss
from state_model import torch_filter,marginal_bce
torch.manual_seed(42)
m=Detector(7)
assert sum(p.numel() for p in m.parameters())==24
lens=[1,3,4,17,64,67]
x=torch.randn(sum(lens),7)
a=m.logits(x,lens,(3,3))
ref=[]
history=[]
for i,t in enumerate(x.split(lens)):
 if i%3==0:history=[]
 history.append(t)
 h=torch.cat(history)
 c=(torch.arange(len(h))*.003).softmax(0)@h
 windows=torch.stack([t[j:j+w].mean(0) for w in sorted({1,4,16,64,len(t)}) for j in range(len(t)-w+1)])
 q=m.step(windows).exp().mean().log().view(1)
 ref.append(torch.cat([q,m.recovery(c),m.reentry(c)]))
ref=torch.stack(ref)
torch.testing.assert_close(a,ref)
for g,h in zip(torch.autograd.grad(a.sum(),tuple(m.parameters())),torch.autograd.grad(ref.sum(),tuple(m.parameters()))):
 torch.testing.assert_close(g,h,atol=3e-6,rtol=3e-5)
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
print("Window and E1 forward and loss gradient PASS")
