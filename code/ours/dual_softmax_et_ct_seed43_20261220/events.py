import torch
from torch import nn
from torch.nn import functional as F
def block(rows,ids):return torch.cat([rows[i] for i in ids])
def prepare(rows,q=None):return rows
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  assert k=='DualCE'
  self.new=nn.Linear(5120,1)
  self.old=nn.Linear(5120,1)
 def forward(self,x):
  e,c=x.split(5120,1)
  s=self.new(e)
  return torch.cat([s,self.old(c),torch.zeros_like(s)],1)
def gate():
 from feature_inputs import check_prefix
 check_prefix()
 net=Events('DualCE')
 x=torch.randn(6,10240)
 z=net(x)
 a,b,c=z.softmax(1).T
 assert torch.all(a+b>=a)
 torch.testing.assert_close(a/c,z[:,0].exp())
 torch.testing.assert_close(b/c,z[:,1].exp())
 F.cross_entropy(z,torch.arange(6)%3).backward()
 assert all(p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in net.parameters())
 print('DUAL PASS',flush=True)
