"""ReProbe with one scalar gate for the attention residual per valid token."""
import torch
from torch import nn
from models import ReProbe

class Arm(ReProbe):
    def __init__(self,k,width):
        assert k=='SEA'
        super().__init__(width)
        with torch.random.fork_rng(devices=[]):
            self.gate=nn.Linear(1024,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,tokens,mask):
        x=self.projection(tokens)
        layer=self.encoder.layers[0]
        assert not layer.norm_first and len(self.encoder.layers)==1
        c=layer.self_attn(x,x,x,key_padding_mask=~mask,need_weights=False)[0]
        g=self.gate(torch.cat((x,c),-1)).sigmoid()
        u=layer.norm1(x+layer.dropout1(g*c))
        v=layer.norm2(u+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(u))))))
        e=(v*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return self.readout(e).squeeze(-1)

def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ref=ReProbe(8).eval()
    torch.manual_seed(42)
    net=Arm('SEA',8).eval()
    for k,v in ref.state_dict().items():
        assert torch.equal(net.state_dict()[k],v)
    mask=torch.arange(7)[None,:]<torch.tensor([[1],[4],[7]])
    x=torch.randn(3,7,8)
    with torch.no_grad():
        net.gate.bias.fill_(100.)
        torch.testing.assert_close(net(x,mask),ref(x,mask),atol=2e-5,rtol=2e-5)
        net.gate.bias.zero_()
        q=net(x,mask)
        x[~mask]=100.
        torch.testing.assert_close(net(x,mask),q,atol=2e-5,rtol=2e-5)
    net.train()(x,mask).sum().backward()
    assert net.gate.weight.grad.norm()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print('ISOLATED PASS',flush=True)
