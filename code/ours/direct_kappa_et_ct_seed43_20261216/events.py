import torch
from torch import nn
from torch.nn import functional as F
def prepare(rows,q=None):return rows
def block(rows,ids):return torch.cat([rows[i] for i in ids])
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  assert k in ('Ke','Kc')
  self.k=k
  self.step=nn.Linear(5120,1)
  self.kappa=nn.Linear(5120,1)
 def forward(self,x):
  e,c=x.split(5120,1)
  q=self.step(e).flatten().sigmoid()
  k=self.kappa(e if self.k=='Ke' else c).flatten().sigmoid()
  p=q.detach()+(1-q.detach())*k
  return torch.stack((q,p.clamp_max(1)),1)
def gate():
 from feature_inputs import check_prefix
 check_prefix()
 x=torch.randn(7,10240)
 for arm in ('Ke','Kc'):
  torch.manual_seed(42)
  net=Events(arm)
  q,p=net(x).T
  k=net.kappa(x[:,:5120] if arm=='Ke' else x[:,5120:]).flatten().sigmoid()
  torch.testing.assert_close(p,q+(1-q)*k)
  p.sum().backward()
  assert not net.step.weight.grad.any() and net.kappa.weight.grad.any()
  if arm=='Ke':ref=q
  else:torch.testing.assert_close(ref,q)
