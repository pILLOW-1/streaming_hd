import torch
from pool_v4 import Detector
torch.manual_seed(42)
m=Detector(9)
x=torch.randn(16,9,requires_grad=True)
def test():
    z=m.logits(x,[1,5,2,1,7],(3,2))
    ref=[]
    for a,b,c in [(0,0,1),(0,1,6),(0,6,8),(8,8,9),(8,9,16)]:
        e=torch.linspace(0,3,c-b).softmax(0)@x[b:c]
        if a==b:prior=[]
        event=[]
        for i,head in enumerate([m.recovery,m.reentry]):
            extra=0 if a==b else torch.logsumexp((m.K(x[a:b]).view(-1,2,16)[:,i]@m.Q(e).view(2,16)[i])/4+torch.cat(prior).log(),0)
            event.append(head(e)+m.beta[i]*extra)
        prior.append(m.step(e).sigmoid().detach().expand(c-b))
        ref.append(torch.cat([m.step(e),*event]))
    r=torch.stack(ref)
    torch.testing.assert_close(z,r,atol=2e-6,rtol=1e-5)
    grad=lambda y:torch.autograd.grad(y.square().sum(),[x,*m.parameters()])
    for u,v in zip(grad(z),grad(r)):torch.testing.assert_close(u,v,atol=3e-6,rtol=1e-5)
test()
with torch.no_grad():m.beta.copy_(torch.tensor([.2,-.45]))
test()
print('strict history OK')
