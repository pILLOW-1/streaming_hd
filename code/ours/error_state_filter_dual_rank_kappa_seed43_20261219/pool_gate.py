import torch
from torch.nn import functional as F
from pool_v4 import scan,direct_loss
from state_model import torch_filter
torch.manual_seed(42)
for yy,cc in [([1,0,0,0,1,0],[1,1,0,0,1,1]),([0]*6,[0]*6),([1]*6,[1]*6)]:
    y,c=map(lambda a:torch.tensor(a,dtype=torch.float64),(yy,cc))
    z=torch.randn(6,3,dtype=torch.float64,requires_grad=True)
    lengths=(3,3)
    o=torch_filter(z,lengths)
    torch.testing.assert_close(scan(z,lengths),o)
    assert (o[[0,3],4]==0).all()
    ref=F.binary_cross_entropy(o[:,0],y)+F.binary_cross_entropy(o[:,1],c)
    for k in (0,1):
        pairs=[F.softplus(z[j,0]-z[i,0]) for i in range(6) for j in range(6) if yy[i] and not yy[j] and cc[j]==k]
        if pairs:ref=ref+torch.stack(pairs).mean()
    if (y==0).any():ref=ref+F.binary_cross_entropy(o[y==0,4],c[y==0])
    loss=direct_loss(z,y,c,lengths)
    torch.testing.assert_close(loss,ref)
    torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.autograd.grad(ref,z)[0])
    assert torch.autograd.grad(scan(z,lengths)[:,4].sum(),z)[0][:,0].abs().sum()==0
print("PASS dual ranking, conditional BCE, trajectory reset and gradient isolation")
