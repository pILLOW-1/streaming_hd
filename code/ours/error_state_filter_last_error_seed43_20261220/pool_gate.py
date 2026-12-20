import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(5).double()
e=torch.randn(9,5,dtype=torch.double)
lengths=(3,1,5)
o=m.read(e,lengths)
ref=[]
for x in e.split(lengths):
    q=m.step(x).flatten().sigmoid().detach()
    for t in range(len(x)):
        p=q[t]
        for i in range(t):
            v=torch.cat([x[i],x[t],x[i]*x[t]])
            p=p+q[i]*(1-q[i+1:t+1]).prod()*m.pair(v).sigmoid()[0]
        ref.append(p)
r=torch.stack(ref)
torch.testing.assert_close(o[:,1],r)
g=torch.autograd.grad(o[:,1].sum(),tuple(m.parameters()))
assert all(x.abs().max()==0 for x in g[:2])
for a,b in zip(g[2:],torch.autograd.grad(r.sum(),tuple(m.pair.parameters()))):
    torch.testing.assert_close(a,b)
assert (o[:,0]<=o[:,1]).all()
torch.testing.assert_close(o[:2],m.read(e[:2],(2,)))
print("PASS last-error marginal, gradient isolation, trajectory reset and causality")
