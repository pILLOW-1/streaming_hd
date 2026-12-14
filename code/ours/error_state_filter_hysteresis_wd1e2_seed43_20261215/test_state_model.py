import sys
import torch
from state_model import _NativeFilter, native_kernel, torch_filter, StateModel
torch.manual_seed(42)
device='cuda' if 'cuda' in sys.argv else 'cpu'
if '--require-native' in sys.argv: assert native_kernel() is not None
lens=[1,2,19,57]
z=torch.randn(sum(lens),3,device=device,dtype=torch.float64,requires_grad=True)
ref=torch_filter(z,lens)
if native_kernel() is not None:
    out=_NativeFilter.apply(z,lens)
    torch.testing.assert_close(out,ref)
    g=torch.randn_like(out)
    torch.testing.assert_close(torch.autograd.grad(out,z,g,retain_graph=True)[0],torch.autograd.grad(ref,z,g)[0],atol=1e-10,rtol=1e-9)
else:out=ref
dz=torch.autograd.grad(out[:,1].sum(),z)[0]
assert dz[:,0].abs().sum()==0 and (dz[:,1:].abs().sum(0)>0).all()
for trajectory in out.detach().split(lens):
    p=M=0.
    for q,y,r,l in trajectory.tolist():
        u=1-r
        s=min(u,max(l,p/M if M else 0))
        p=q+(1-q)*M*s
        M=q+(1-q)*M
        assert abs(p-y)<1e-10 and q<=y<=M+1e-10
        assert abs(min(u,max(l,s))-s)<1e-10
model=StateModel(13).to(device)
x=torch.randn(sum(lens),13,device=device)
a=model.forward_batch_events(x,lens)
b=model.forward_batch_events(x[:22],[1,2,19])
torch.testing.assert_close(a[:22],b)
print('HYSTERESIS_FORWARD_BACKWARD_HISTORY_PASS')

