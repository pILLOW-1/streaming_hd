import torch
from state_model import StateModel,prior_log_age,torch_filter,native_kernel
import numpy as np
torch.manual_seed(42)
assert native_kernel() is not None
net=StateModel(7).double().cuda()
net.duration.data.copy_(torch.tensor([-.7,.2]))
x=torch.randn(12,7,device='cuda',dtype=torch.double)
lens=(7,5)
def age(c):
    return torch.as_tensor(prior_log_age(c),device=x.device,dtype=x.dtype)
t=torch.cat([age([0,1,1,0,0,1,0]),age([1,0,1,1,1])])
torch.testing.assert_close(t.expm1(),x.new_tensor([[0,0],[0,0],[1,0],[2,0],[0,1],[0,2],[1,0],[0,0],[1,0],[0,1],[1,0],[2,0]]))
z=torch.cat([net.step(x),net.recovery(x),net.reentry(x)],1)
target=torch_filter(torch.cat((z[:,:1],z[:,1:]+net.duration*t),1),lens)
out=net.forward_batch_events(x,lens,teacher=t)
torch.testing.assert_close(out,target)
v=torch.randn_like(out)
for a,b in zip(*(torch.autograd.grad((u*v).sum(),tuple(net.parameters()),retain_graph=True) for u in [out,target])):
    torch.testing.assert_close(a,b)
assert torch.autograd.grad(out[:,1].sum(),net.step.weight)[0].abs().max()==0
with torch.no_grad():
    net.eval()
    result=net.forward_batch_events(x,lens)
    for traj,pred in zip(z.split(lens),result.split(lens)):
        p=w=ap=rw=0.
        for row,observed in zip(traj,pred):
            ages=x.new_tensor([ap/p if p else 0.,rw/w if w else 0.])
            q=row[0].sigmoid().item()
            r,h=(row[1:]+net.duration*ages.log1p()).sigmoid().tolist()
            p,w=q+(1-q)*(p*(1-r)+w*h),(1-q)*(p*r+w*(1-h))
            ap,rw=p+ap*(1-(1-q)*r),w+rw*(1-q)*(1-h)
            torch.testing.assert_close(observed,x.new_tensor([q,p,r,h]))
print('E3_PASS')