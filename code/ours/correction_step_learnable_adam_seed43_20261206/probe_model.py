"""Frozen token features, residual content query, scalar-factorized linear readout."""
import torch
from torch import nn

class Probe(nn.Module):
 def __init__(self,width=5120,learnable=True):
  super().__init__();self.w=nn.Parameter(torch.zeros(width));self.b=nn.Parameter(torch.zeros(()));self.u=nn.Parameter(torch.zeros(width),requires_grad=learnable)
 def token_logits(self,h,lengths,pos):
  # Equivalent to w.T @ sum_j softmax(3pos+u.T h_j)*h_j + b.
  z=h@self.u+pos;maximum=torch.segment_reduce(z,'max',lengths=lengths).detach()
  a=(z-torch.repeat_interleave(maximum,lengths)).exp();den=torch.segment_reduce(a,'sum',lengths=lengths)
  return torch.segment_reduce(a*(h@self.w),'sum',lengths=lengths)/den+self.b
 def pooled_logits(self,x):return x@self.w+self.b
 def regularizer(self,n):return .5*(self.w.square().sum()+(self.u.square().sum()if self.u.requires_grad else 0))/n

def gate():
 torch.manual_seed(42);h=torch.randn(17,11,device='cuda');lengths=torch.tensor([3,5,9],device='cuda');pos=torch.cat([3*torch.linspace(0,1,k,device='cuda')for k in [3,5,9]])
 p=Probe(11).cuda()
 with torch.no_grad():p.w.normal_(0,.1);p.u.normal_(0,.03)
 out=p.token_logits(h,lengths,pos);bags=[];offset=0
 for n in [3,5,9]:
  x=h[offset:offset+n];s=pos[offset:offset+n]+x@p.u;bags.append((s.softmax(0)[:,None]*x).sum(0));offset+=n
 ref=torch.stack(bags)@p.w+p.b;torch.testing.assert_close(out,ref,atol=2e-6,rtol=2e-6)
 g1=torch.autograd.grad(out.sum(),list(p.parameters()),retain_graph=True);g2=torch.autograd.grad(ref.sum(),list(p.parameters()))
 for a,b in zip(g1,g2):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)
 p=Probe(11).cuda();v=p.token_logits(h,lengths,pos);assert torch.equal(v,torch.zeros(3,device='cuda'))
 p.w.data.normal_(0,.1);offset=0;fixed=[]
 for n in [3,5,9]:
  x=h[offset:offset+n];weight=pos[offset:offset+n].exp();weight/=weight.sum();fixed.append((x*weight[:,None]).sum(0)@p.w);offset+=n
 torch.testing.assert_close(p.token_logits(h,lengths,pos),torch.stack(fixed),atol=2e-6,rtol=2e-6);p.w.data.zero_()
 y=torch.tensor([0.,1.,0.],device='cuda');opt=torch.optim.Adam(p.parameters(),lr=.001)
 for step in range(2):
  opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(p.token_logits(h,lengths,pos),y)+p.regularizer(3);loss.backward()
  if step==0:assert torch.equal(p.u.grad,torch.zeros_like(p.u.grad))
  else:assert float(p.u.grad.abs().max())>0
  opt.step()
 # Full-batch gradient accumulation must match one full loss before Adam step.
 a=Probe(11).cuda();b=Probe(11).cuda();a.w.data.normal_();a.u.data.normal_(0,.01);b.load_state_dict(a.state_dict())
 torch.nn.functional.binary_cross_entropy_with_logits(a.token_logits(h,lengths,pos),y).backward()
 first=0
 for index,n in enumerate([3,5,9]):
  torch.nn.functional.binary_cross_entropy_with_logits(b.token_logits(h[first:first+n],lengths[index:index+1],pos[first:first+n]),y[index:index+1],reduction='sum').div(3).backward();first+=n
 for x,z in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,z.grad,atol=3e-6,rtol=3e-6)
 return dict(status='PASS',factorized_forward_and_all_parameter_gradients=True,full_batch_micro_accumulation=True,zero_query_fixed_exponential_start=True,query_gradient_after_head_update=True,no_history_input=True)
