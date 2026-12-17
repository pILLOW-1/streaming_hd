from worker import *
from torch import nn
from torch.nn import functional as F
from state_model import _NativeFilter,Interval

def block(rows,ids):
 xs=[rows[i]for i in ids]
 return torch.cat(xs),tuple(map(len,xs))

class Events(nn.Module):
 def __init__(self,k,d=5120):
  super().__init__()
  self.k=k
  self.rho=nn.Linear(d,1)
  self.eta=nn.Linear(d,1)
 def forward(self,b,q,y=None):
  e,lens=b
  z=torch.cat((q.detach()[:,None],self.rho(e).double(),self.eta(e).double()),1)
  scores=_NativeFilter.apply(z,lens)[:,:2]
  if y is None:return scores
  return scores,0.
def gate():
 torch.manual_seed(42)
 net=Events('Independent',4)
 e=torch.randn(7,4);q=torch.rand(7,dtype=torch.double,requires_grad=True)
 v=net((e,(4,3)),q)
 a=[]
 for i in range(7):
  if i in [0,4]:p=w=0.
  r=net.rho(e[i]).flatten()[0].double().sigmoid();h=net.eta(e[i]).flatten()[0].double().sigmoid();g=q[i].detach()
  p,w=g+(1-g)*(p*(1-r)+w*h),(1-g)*(p*r+w*(1-h))
  a.append(p)
 torch.testing.assert_close(v[:,1],torch.stack(a),atol=1e-6,rtol=1e-5)
 assert torch.equal(v[:,0],q)
 v[:,1].sum().backward();assert q.grad is None and all(z.grad.isfinite().all() for z in net.parameters())
 print('INDEPENDENT_WD_PASS')
