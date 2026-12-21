import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(5).double()
x=torch.randn(9,5,dtype=torch.double)
lens=(3,1,5)
for tied in (False,True):
    if tied:
        with torch.no_grad():
            m.step.weight[1].copy_(m.step.weight[0])
            m.step.bias[1].copy_(m.step.bias[0])
    y=m.read(x,lens)
    ref=[]
    for e in x.split(lens):
        p=r=e.new_zeros(())
        for h in e:
            a,b=m.step(h).sigmoid()
            u,v=m.events(h).sigmoid()
            q=(1-p.detach())*a+p.detach()*b
            a,b=a.detach(),b.detach()
            if tied:
                p,r=a+(1-a)*(p*(1-u)+r*v),(1-a)*(p*u+r*(1-v))
            else:
                clean=1-p-r
                p,r=clean*a+p*(1-(1-b)*u)+r*(a+(1-a)*v),p*(1-b)*u+r*(1-a)*(1-v)
            ref.append(torch.stack((q,p)))
    z=torch.stack(ref)
    torch.testing.assert_close(y,z)
    for j in [0,1]:
        weight=torch.randn_like(y[:,j])
        g,k=[torch.autograd.grad((t[:,j]*weight).sum(),tuple(m.parameters()),retain_graph=True) for t in [y,z]]
        for l,w in zip(g,k):torch.testing.assert_close(l,w)
        assert all(t.abs().max()==0 for t in (g[:2] if j else g[2:]))
    assert (y[:,0]<=y[:,1]).all() and (y<=1).all()
    torch.testing.assert_close(y[:2],m.read(x[:2],(2,)))
print('PASS reference, tied reduction, gradients, resets, causality')
