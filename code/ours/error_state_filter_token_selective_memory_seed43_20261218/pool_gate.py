import torch
from pool_v4 import Detector
torch.manual_seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
m=Detector(17).double().to(device)
with torch.no_grad():
    m.gates.weight.normal_(0,.25)
    m.gates.bias.fill_(-1.)
lens=[2,4,1,6,3,5,7,9,1]
splits=(1,3,5)
x=torch.randn((sum(lens),17),device=device,dtype=torch.double,requires_grad=True)
out=m.logits(x,lens,splits)
it=iter(x.split(lens))
ref=[]
for n in splits:
    mem=x.new_zeros(2,17)
    for i in range(n):
        step=next(it)
        w=torch.linspace(0,3,len(step),device=device,dtype=x.dtype).softmax(0)
        for h in step:
            mem=mem+torch.sigmoid(m.gates(h))[:,None]*(h-mem)
        ref.append(torch.cat((m.step(w@step),m.recovery(mem[0]),m.reentry(mem[1]))))
ref=torch.stack(ref)
torch.testing.assert_close(ref,out,rtol=1e-9,atol=1e-10)
grad=torch.randn_like(ref)
grads=[torch.autograd.grad((p*grad).sum(),[x,*m.parameters()]) for p in (ref,out)]
for a,b in zip(*grads):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
print("PASS explicit token updates, resets, values and gradients",device)
