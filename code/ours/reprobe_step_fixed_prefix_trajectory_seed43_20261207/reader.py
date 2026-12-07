"""Paper-form step-local ReProbe; fixed-exponential Prefix remains FP32."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

class Detector(nn.Module):
 def __init__(self,baseline,input_dim=5120,width=512,heads=16,ffn=2048,dropout=.1):
  super().__init__();self.conditional_prefix=copy.deepcopy(baseline.conditional_prefix)
  self.projection=nn.Linear(input_dim,width)
  self.encoder=nn.TransformerEncoderLayer(width,heads,ffn,dropout,activation='gelu',batch_first=True,norm_first=False)
  self.classifier=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,1))
 def step_logits(self,tokens,lengths):
  valid=torch.arange(tokens.shape[1],device=tokens.device)[None,:]<lengths[:,None]
  x=self.projection(tokens.detach());x=self.encoder(x,src_key_padding_mask=~valid)
  mean=(x*valid.unsqueeze(-1)).sum(1)/lengths[:,None].to(x.dtype)
  return self.classifier(mean).flatten().float()
 def log_probabilities(self,step_logit,prefix):
  # Keep the original Prefix head arithmetic outside Step autocast.
  r=self.conditional_prefix(prefix.float()).flatten()
  return torch.stack((F.logsigmoid(step_logit),F.logsigmoid(-step_logit)+F.logsigmoid(r),F.logsigmoid(-step_logit)+F.logsigmoid(-r)),1)

def gate(baseline):
 torch.backends.mha.set_fastpath_enabled(False);torch.manual_seed(7)
 m=Detector(baseline,input_dim=12,width=32,heads=4,ffn=64,dropout=0.).cuda();m.eval()
 assert all(torch.equal(a,b)for a,b in zip(m.conditional_prefix.parameters(),baseline.conditional_prefix.parameters()))
 x=torch.randn(3,17,12,device='cuda',requires_grad=True);lens=torch.tensor([5,9,17],device='cuda');c=torch.randn(3,5120,device='cuda')
 a=m.step_logits(x,lens);b=torch.cat([m.step_logits(x[i:i+1,:int(n)],torch.tensor([n],device='cuda'))for i,n in enumerate(lens.tolist())])
 torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
 changed=x.detach().clone();changed[0,5:]+=100;changed[1,9:]-=100
 torch.testing.assert_close(a,m.step_logits(changed,lens),rtol=0,atol=0)
 changed=x.detach().clone();changed[1:]+=100
 torch.testing.assert_close(a[:1],m.step_logits(changed,lens)[:1],rtol=0,atol=0)
 lp=m.log_probabilities(a,c);torch.testing.assert_close(lp.exp().sum(1),torch.ones(3,device='cuda'));assert torch.all(lp.exp()[:,0]<=lp.exp()[:,:2].sum(1))
 (-lp[torch.arange(3,device='cuda'),torch.tensor([0,1,2],device='cuda')]).mean().backward()
 assert x.grad is None and all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters())
 return dict(status='PASS',step_local_no_cross_step_attention=True,padding_invariant=True,padded_vs_individual_step_equal=True,frozen_generator=True,original_Prefix_initialization_exact=True,valid_NUR=True,finite_all_parameter_gradients=True,additional_TEST_replays=0)
