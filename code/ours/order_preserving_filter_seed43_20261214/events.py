import torch
from torch.nn import functional as F
from state_model import StateModel

def prepare(rows,q=None):
 return rows
def block(rows,ids):
 seq=[rows[i] for i in ids]
 return torch.cat(seq).cuda(),tuple(map(len,seq))

class Events(StateModel):
 def __init__(self,k,width=5120):
  assert k=='OP'
  super().__init__(width)
 def forward(self,b):
  return self.forward_batch(*b)

def gate():
 torch.manual_seed(42)
 net=Events('OP',7).cuda().double()
 x=torch.randn(19,7,device='cuda',dtype=torch.double)
 lengths=(1,5,13)
 y=net.forward_batch_events(x,lengths)
 q,g,s=[h(x).flatten().sigmoid() for h in [net.step,net.recovery,net.reentry]]
 out=[]
 for seq in torch.stack([q,g,s],1).split(lengths):
  p=w=0.
  for a,b,c in seq:
   r=b*(1-c);e=b*c;v=a.detach()
   p,w=v+(1-v)*(p*(1-r)+w*e),(1-v)*(p*r+w*(1-e))
   out.append(torch.stack([a,p,r,e]))
 ref=torch.stack(out)
 torch.testing.assert_close(y,ref,rtol=1e-8,atol=1e-10)
 assert (y[:,2:].sum(1)<=1).all()
 for z in [y,ref]:
  net.zero_grad();z[:,1].sum().backward()
  assert net.step.weight.grad.abs().max()==0
  grad=torch.cat([h.weight.grad.flatten() for h in (net.recovery,net.reentry)])
  if z is y:saved=grad.clone()
  else:torch.testing.assert_close(grad,saved,rtol=1e-7,atol=1e-9)
 print('OP forward, gradient, monotonicity and reset PASS',flush=True)
