import math
import torch
from torch import nn
from models import ReProbe


def transport(z, mask, prototypes, eps=32., steps=20):
    # [batch, class, token, prototype]. Uniform mass on real tokens only.
    z=z.float()
    k=prototypes.shape[1]
    cost=(z.square().sum(-1)[:,None,:,None]+prototypes.square().sum(-1)[None,:,None,:]
          -2*(z[:,None]@prototypes.transpose(-1,-2)))
    mass=mask[:,None,:,None].float()/mask.sum(1)[:,None,None,None]
    kernel=-cost/eps
    v=0.
    for _ in range(steps):
        plan=(kernel+v).softmax(-1)*mass
        v=v-(k*plan.sum(-2,keepdim=True)).clamp_min(1e-30).log()
    log_cond=(kernel+v).log_softmax(-1)
    plan=mass*log_cond.exp()
    # The entropy contribution of the row marginal cancels between classes.
    return (plan*(cost+eps*log_cond)).sum((-1,-2)),plan


class Arm(ReProbe):
    def __init__(self,k,width):
        super().__init__(width)
        assert k=='OT'
        self.prototypes=nn.Parameter(torch.randn(2,8,512))
        self.gamma=nn.Parameter(torch.zeros(1))

    def forward(self,tokens,mask=None):
        if mask is None:
            mask=torch.ones(tokens.shape[:2],dtype=torch.bool,device=tokens.device)
        z=self.encoder(self.projection(tokens),src_key_padding_mask=~mask)
        mu=(z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        d,_=transport(z,mask,self.prototypes)
        # Historical ReProbe scores correctness. Prototype 0 clean, 1 erroneous.
        return self.readout(mu).squeeze(-1)+self.gamma*(d[:,1]-d[:,0])


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    a=torch.randn(3,12,8)
    mask=torch.arange(12)[None,:]<torch.tensor([[1],[5],[12]])
    torch.manual_seed(42)
    ref=ReProbe(8).eval()(a,mask).detach()
    torch.manual_seed(42)
    m=Arm('OT',8).eval()
    with torch.no_grad():
        torch.testing.assert_close(m(a,mask),ref)
        m.gamma.fill_(.01)
        torch.testing.assert_close(m(a,mask)[0],m(a[:1,:1],mask[:1,:1])[0],atol=2e-5,rtol=1e-5)
        z=torch.randn(3,12,512)
        d,p=transport(z,mask,m.prototypes)
        torch.testing.assert_close(p.sum(-1),(mask/mask.sum(1,keepdim=True))[:,None].expand(-1,2,-1))
        assert (p.sum(-2)-.125).abs().max()<.002
        d,_=transport(z,mask,m.prototypes[:,:1])
        direct=((z[:,None]-m.prototypes[None,:,:1]).square().sum(-1)*mask[:,None]).sum(-1)/mask.sum(1,keepdim=True)
        torch.testing.assert_close(d,direct)
    m.train()(a,mask).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.prototypes.grad.norm()>0
    print('ISOLATED PASS',flush=True)
