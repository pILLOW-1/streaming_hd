import torch
from torch import nn
from torch.nn import functional as F
from models import ReProbe


class Arm(nn.Module):
    def __init__(self,k,width):
        super().__init__()
        assert k=='CDR'
        core=ReProbe(width)
        self.projection=core.projection
        self.encoder=core.encoder
        self.readout=nn.Sequential(nn.Linear(1024,512),nn.LayerNorm(512),
            nn.GELU(),nn.Dropout(.1),nn.Linear(512,1,bias=False))
        self.bias=nn.Parameter(torch.zeros(1))
        self.prior=core.readout
        self.aux=True

    def forward(self,tokens,mask):
        x=self.projection(tokens)
        n=x.size(1)
        future=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        c=self.encoder(x,mask=future,is_causal=True,src_key_padding_mask=~mask)
        past=F.pad(c[:,:-1],(0,0,1,0))
        inc=self.readout(torch.cat([x,past],-1)).squeeze(-1).masked_fill(~mask,0.)
        if self.training:
            b=torch.cat([self.bias.expand(x.size(0),1),self.prior(past[:,1:]).squeeze(-1)],1)
            self.cache=(b,b.detach()+inc,mask)
        return self.bias+inc.cumsum(1)[:,-1]

    def intermediate(self,y):
        b,updated,mask=self.cache
        del self.cache
        def aux_loss(s):
            v=F.binary_cross_entropy_with_logits(s,y[:,None].expand_as(s),
                pos_weight=s.new_tensor(3.),reduction='none')
            return ((v*mask).sum(1)/mask.sum(1)).sum()
        return aux_loss(b)+aux_loss(updated)


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    m=Arm('CDR',8).eval()
    x=torch.randn(2,6,8)
    mask=torch.arange(6)[None,:]<torch.tensor([[1],[6]])
    with torch.no_grad():
        ref=m(x,mask)
        torch.testing.assert_close(ref[0],m(x[:1,:1],mask[:1,:1])[0],atol=1e-5,rtol=1e-5)
        m.training=True
        torch.testing.assert_close(m(x,mask),ref)
        b,s,_=m.cache
        torch.testing.assert_close(b[:,0],m.bias.expand(2))
        torch.testing.assert_close(ref,m.bias+((s-b)*mask).sum(1))
        x[:,3:]+=10
        m(x,mask)
        torch.testing.assert_close(m.cache[0][:,:4],b[:,:4])
        torch.testing.assert_close(m.cache[1][:,:3],s[:,:3])
    for n in [1,6]:
        m.zero_grad(set_to_none=True)
        z=m.train()(x[:,:n],mask[:,:n])
        b,s,_=m.cache
        assert torch.autograd.grad(s.sum(),b,allow_unused=True,retain_graph=True)[0] is None
        loss=z.sum()+m.intermediate(torch.tensor([1.,0.]))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print('ISOLATED PASS',flush=True)
