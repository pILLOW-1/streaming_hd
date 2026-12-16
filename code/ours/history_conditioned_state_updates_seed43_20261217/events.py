import torch,math
from torch import nn
from torch.nn import functional as F
from state_model import StateModel,_NativeFilter,torch_filter

def prepare(rows,q=None):
 assert all(len(e)>0 for e in rows)
 out=[]
 for e in rows:
  m=torch.zeros_like(e)
  m[1:]=e[:-1].cumsum(0)/torch.arange(1,len(e),device=e.device)[:,None]
  out.append((e,(e-m).abs()))
 return out

def block(rows,ids):
 x=[rows[i] for i in ids]
 return torch.cat([a for a,h in x]),torch.cat([h for a,h in x]),[len(a) for a,h in x]

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  h=StateModel(5120)
  self.step=h.step
  self.r=h.recovery
  self.b=h.reentry
  self.g=nn.Linear(5120,1)
  nn.init.zeros_(self.g.weight)
  nn.init.constant_(self.g.bias,math.log(.05/.95))
 def logits(self,b):
  e,h,_=b
  z=F.linear(e,torch.cat([self.r.weight,self.b.weight]),torch.cat([self.r.bias,self.b.bias]))
  return torch.logit((z.double().sigmoid()*self.g(h).double().sigmoid()).clamp(1e-15,1-1e-15))
 def forward(self,b,q=None):
  q=self.step(b[0]).double()
  logits=torch.cat([q,self.logits(b)],1)
  return _NativeFilter.apply(logits,b[-1])[:,:2]

def gate():
 a=Events('HistoryGate').cuda()
 q=torch.rand(7,device='cuda',requires_grad=True)
 rows=[torch.randn(n,5120,device='cuda') for n in (4,3)]
 b=block(prepare(rows,q),[0,1])
 torch.testing.assert_close(b[1][4],rows[1][0].abs())
 torch.testing.assert_close(b[1][3],(rows[0][3]-rows[0][:3].mean(0)).abs())
 torch.testing.assert_close(a.g(b[1]).sigmoid(),torch.full_like(q[:,None],.05))
 y=a(b)
 ref=torch_filter(torch.cat([a.step(b[0]).double(),a.logits(b)],1),b[-1])[:,:2]
 torch.testing.assert_close(y,ref)
 for u,v in zip(torch.autograd.grad(y.sum(),a.parameters()),torch.autograd.grad(ref.sum(),a.parameters())):
  torch.testing.assert_close(u,v,rtol=1e-4,atol=1e-5)
