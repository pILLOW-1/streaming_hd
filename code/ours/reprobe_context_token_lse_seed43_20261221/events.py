import torch
from torch import nn
from models import ReProbe

class Arm(ReProbe):
    def __init__(self,k,width):
        super().__init__(width)
        assert k=='LSE'
        self.log_tau=nn.Parameter(torch.zeros(1))

    def forward(self,tokens,mask=None):
        if mask is None:
            mask=torch.ones(tokens.shape[:2],device=tokens.device,dtype=torch.bool)
        z=self.encoder(self.projection(tokens),src_key_padding_mask=~mask)
        s=self.readout(z).squeeze(-1).float()
        tau=self.log_tau.exp()
        a=(s/tau).masked_fill(~mask,-torch.inf)
        return tau*(a.logsumexp(1)-mask.sum(1).float().log())

def verify():
    torch.manual_seed(42)
    model=Arm('LSE',8).eval()
    x=torch.randn(3,6,8)
    mask=torch.arange(6)[None,:]<torch.tensor([[1],[3],[6]])
    for tau in (1.,.4,2.):
        with torch.no_grad():
            model.log_tau.fill_(torch.tensor(tau).log())
            out=model(x,mask)
            for i,n in enumerate([1,3,6]):
                z=model.encoder(model.projection(x[i:i+1,:n]))
                s=model.readout(z).double()
                ref=tau*(s/tau).exp().mean().log()
                torch.testing.assert_close(out[i],ref.float(),atol=1e-5,rtol=1e-5)
    model.train()(x,mask).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.log_tau.grad.abs().item()>0
    print('ISOLATED PASS',flush=True)
