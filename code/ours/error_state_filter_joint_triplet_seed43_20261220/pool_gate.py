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
    u=torch.logit(o[:,1],eps=1e-12)
    triples=[]
    for a in range(6):
        for b in range(6):
            for j in range(6):
                if yy[a] and not yy[b] and cc[b] and not cc[j]:
                    shared=torch.minimum(z[a,0]-z[j,0],u[a]-u[j])
                    triples.append(torch.log(1+(-shared).exp()+(z[b,0]-z[a,0]).exp()+(u[j]-u[b]).exp()))
    if triples:ref=ref+torch.stack(triples).mean()
    loss=direct_loss(z,y,c,lengths)
    torch.testing.assert_close(loss,ref)
    torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.autograd.grad(ref,z)[0])
    assert torch.autograd.grad(scan(z,lengths)[:,4].sum(),z)[0][:,0].abs().sum()==0
print("PASS joint triplet loss and gradients, trajectory reset and gradient isolation")
