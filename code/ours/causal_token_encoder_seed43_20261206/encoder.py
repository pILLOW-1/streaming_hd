import math
import torch
from torch import nn
from torch.nn import functional as F

class TokenEncoder(nn.Module):
    def __init__(self,input_dim=5120,width=64,heads=2,ffn=128,dropout=.1):
        super().__init__();self.width=width;self.heads=heads;self.dropout=dropout
        self.projection=nn.Linear(input_dim,width,bias=False)
        self.ln1=nn.LayerNorm(width);self.ln2=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width,bias=False);self.attout=nn.Linear(width,width,bias=False)
        self.ff1=nn.Linear(width,ffn,bias=False);self.ff2=nn.Linear(ffn,width,bias=False)
        self.final=nn.LayerNorm(width);self.step=nn.Linear(width,1);self.prefix=nn.Linear(width,1)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
    def rope(self,x):
        n=x.shape[-2];d=x.shape[-1]
        angle=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*10000.**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
        a,b=x[...,::2],x[...,1::2];co,si=angle.cos().to(x.dtype),angle.sin().to(x.dtype)
        return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)
    def forward(self,hidden,endpoints):
        # One full causal pass per trajectory; raw generator states never receive gradients.
        x=self.projection(hidden.detach());n=len(x)
        q,k,v=self.qkv(self.ln1(x)).view(n,3,self.heads,self.width//self.heads).permute(1,2,0,3).unbind(0)
        q,k=self.rope(q),self.rope(k)
        a=F.scaled_dot_product_attention(q.unsqueeze(0),k.unsqueeze(0),v.unsqueeze(0),is_causal=True,dropout_p=self.dropout if self.training else 0.)
        a=a.squeeze(0).transpose(0,1).reshape(n,self.width)
        x=x+F.dropout(self.attout(a),self.dropout,self.training)
        x=x+F.dropout(self.ff2(F.gelu(self.ff1(self.ln2(x)))),self.dropout,self.training)
        u=self.final(x[endpoints]);s=self.step(u).flatten().float();p=self.prefix(u).flatten().float()
        # N=new error; U=no new error but unresolved; R=no remaining error.
        return torch.stack((F.logsigmoid(s),F.logsigmoid(-s)+F.logsigmoid(p),F.logsigmoid(-s)+F.logsigmoid(-p)),1)

def gate(device):
    torch.manual_seed(7);m=TokenEncoder(12,16,2,32,0.).to(device)
    x=torch.randn(17,12,device=device,requires_grad=True);ends=torch.tensor([3,8,16],device=device)
    m.eval();a=m(x,ends);b=m(x[:9],ends[:2]);torch.testing.assert_close(a[:2],b,rtol=2e-5,atol=2e-6)
    altered=x.detach().clone();altered[9:]+=100
    torch.testing.assert_close(a[:2],m(altered,ends)[:2],rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(a.exp().sum(1),torch.ones(3,device=device))
    assert torch.all(a.exp()[:,0]<=a.exp()[:,:2].sum(1))
    (-a[torch.arange(3,device=device),torch.tensor([0,1,2],device=device)]).mean().backward()
    assert x.grad is None and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    return dict(status='PASS',causal_prefix_identity=True,future_perturbation_invariant=True,CE3_probabilities=True,generator_detached=True,all_detector_parameters_trainable=True)
