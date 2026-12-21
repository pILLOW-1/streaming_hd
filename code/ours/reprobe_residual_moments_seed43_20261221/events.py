import torch
from torch import nn
from models import ReProbe

class Arm(ReProbe):
    def __init__(self,k,width):
        super().__init__(width)
        assert k in ('E1','E2','E3')
        self.k=k
        if k!='E1':
            self.f=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,128))
        if k=='E3':
            self.hidden=nn.Sequential(nn.Linear(640,128),nn.GELU())
        self.final=nn.Linear(512 if k=='E1' else 128,1,bias=k=='E3')
        nn.init.zeros_(self.final.weight)
        if self.final.bias is not None:nn.init.zeros_(self.final.bias)

    def forward(self,tokens,mask=None):
        if mask is None:mask=torch.ones(tokens.shape[:2],dtype=torch.bool,device=tokens.device)
        z=self.encoder(self.projection(tokens),src_key_padding_mask=~mask)
        def mean(x):
            return (x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        mu=mean(z)
        r=z-mu[:,None]
        v=mean(r.square() if self.k=='E1' else self.f(r))
        if self.k=='E3':v=self.hidden(torch.cat((mu,v),dim=-1))
        return (self.readout(mu)+self.final(v)).squeeze(-1)

def verify():
    torch.set_num_threads(1)
    a=torch.randn(2,5,8)
    mask=torch.arange(5)[None,:]<torch.tensor([[1],[5]])
    torch.manual_seed(42)
    ref=ReProbe(8).eval()(a,mask).detach()
    for k in ('E1','E2','E3'):
        torch.manual_seed(42)
        m=Arm(k,8).eval()
        with torch.no_grad():
            torch.testing.assert_close(m(a,mask),ref)
            m.final.weight.normal_(0,.01)
            torch.testing.assert_close(m(a,mask)[0],m(a[:1,:1],mask[:1,:1])[0],atol=1e-5,rtol=1e-5)
        m.train()(a,mask).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print('ISOLATED PASS',flush=True)
