import torch
from torch import nn
from torch.nn import functional as F
def block(rows,ids):return torch.cat([rows[i] for i in ids])
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.step=nn.Linear(5120,1)
 def logits(self,b):return self.step(b).double()
def verify():
 torch.manual_seed(42)
 a=Events('StepOnly').cuda()
 x=torch.randn(8,5120,device='cuda')
 z=a.logits(x).flatten()
 torch.testing.assert_close(z,(x@a.step.weight.T+a.step.bias).flatten().double())
 F.binary_cross_entropy(z.sigmoid(),torch.arange(8,device='cuda').double()%2).backward()
 assert a.step.weight.grad.abs().sum()>0 and sum(v.numel() for v in a.parameters())==5121
 print('ISOLATED PASS',flush=True)
