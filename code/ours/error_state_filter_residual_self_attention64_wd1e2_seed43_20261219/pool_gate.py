import torch
from pool_v4 import Detector
from state_model import StateModel
torch.manual_seed(42)
base=StateModel(32).cuda()
torch.manual_seed(42)
m=Detector(32).cuda()
x=torch.randn(35,32,device='cuda',requires_grad=True)
lens=[3,1,7,4,13,7]
splits=(3,3)
def ref(net,attention):
    out=[]
    for t in x.split(lens):
        w=torch.linspace(0,3,len(t),device=x.device).softmax(0)
        if attention:
            q,k,v=net.qkv(t).chunk(3,-1)
            t=t+net.out(torch.softmax(q@k.T/8,1)@v)
        e=w@t
        out.append(torch.cat([head(e) for head in (net.step,net.recovery,net.reentry)]))
    return torch.stack(out)
torch.testing.assert_close(m.logits(x,lens,splits),ref(base,False),rtol=1e-5,atol=2e-6)
with torch.no_grad():m.out.weight.normal_(0,.04)
a=m.logits(x,lens,splits);b=ref(m,True)
torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
args=[x,*m.parameters()]
for g,h in zip(torch.autograd.grad(a.sum(),args),torch.autograd.grad(b.sum(),args)):
    torch.testing.assert_close(g,h,rtol=2e-4,atol=2e-5)
y=x.detach().clone();y[3:]=0
torch.testing.assert_close(m.logits(y,lens,splits)[0],a[0])
print('PASS zero initialization, explicit attention, isolation and gradients')
