import torch
from torch import nn
from torch.nn import functional as F
from models import ReProbe

class Arm(nn.Module):
    def __init__(self,k,width):
        super().__init__()
        core=ReProbe(width)
        self.projection=core.projection
        self.encoder=core.encoder if k!='E1' else None
        self.readout=nn.Sequential(nn.Linear(1024 if self.encoder else 512,512),
            nn.LayerNorm(512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,1,bias=False))
        self.bias=nn.Parameter(torch.zeros(1))
        self.aux=k=='E3'

    def forward(self,tokens,mask):
        x=self.projection(tokens)
        if self.encoder:
            n=x.size(1)
            future=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
            c=self.encoder(x,mask=future,is_causal=True,src_key_padding_mask=~mask)
            x=torch.cat([x,F.pad(c[:,:-1],(0,0,1,0))],-1)
        inc=self.readout(x).squeeze(-1).masked_fill(~mask,0.)
        logits=self.bias+inc.float().cumsum(1)
        if self.training and self.aux:
            self.prefix=(logits,mask)
        return logits[:,-1]

    def intermediate(self,y):
        v,mask=self.prefix
        del self.prefix
        losses=F.binary_cross_entropy_with_logits(v,y[:,None].expand_as(v),reduction='none')
        return ((losses*mask).sum(1)/mask.sum(1)).sum()

def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for k in ['E1','E2','E3']:
        m=Arm(k,8).eval()
        a=torch.randn(2,5,8)
        valid=torch.arange(5)[None,:]<torch.tensor([[1],[5]])
        with torch.no_grad():
            torch.testing.assert_close(m(a,valid)[0],m(a[:1,:1],valid[:1,:1])[0],atol=1e-5,rtol=1e-5)
            if m.aux:
                m.training=True
                out=m(a,valid)
                z=m.prefix[0].clone()
                torch.testing.assert_close(out,z[:,-1])
                a[:,3:]+=10
                m(a,valid)
                torch.testing.assert_close(m.prefix[0][:,:3],z[:,:3])
        out=m.train()(a,valid)
        loss=out.sum()
        if m.aux:loss=loss+m.intermediate(torch.tensor([1.,0.]))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print('ISOLATED PASS',flush=True)
