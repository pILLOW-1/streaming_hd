"""Avoid retaining the dense token-weight product; frozen token inputs only."""
import torch

class FrozenTokenWeightedSum(torch.autograd.Function):
 @staticmethod
 def forward(ctx,tokens,weights,lengths):
  assert not tokens.requires_grad
  ctx.save_for_backward(tokens,lengths)
  out=torch.empty((len(lengths),tokens.shape[1]),device=tokens.device,dtype=tokens.dtype)
  for first in range(0,tokens.shape[1],512):
   last=min(first+512,tokens.shape[1])
   out[:,first:last]=torch.segment_reduce(tokens[:,first:last]*weights[:,None],'sum',lengths=lengths)
  return out
 @staticmethod
 def backward(ctx,gradient):
  tokens,lengths=ctx.saved_tensors
  owner=torch.repeat_interleave(torch.arange(len(lengths),device=tokens.device),lengths)
  # Each row retains the original width-wise reduction and FP32 arithmetic.
  pieces=[]
  for first in range(0,len(tokens),8192):
   last=min(first+8192,len(tokens))
   pieces.append((tokens[first:last]*gradient[owner[first:last]]).sum(dim=1))
  return None,torch.cat(pieces),None

def step_representations(self,tokens,lengths):
 assert tokens.ndim==2 and tokens.shape[1]==self.width
 assert lengths.ndim==1 and bool((lengths>0).all()) and int(lengths.sum())==len(tokens)
 if self.arm=='last_token_both':return tokens[lengths.cumsum(0)-1]
 logits=self.token_scorer(tokens).flatten()
 owner=torch.repeat_interleave(torch.arange(len(lengths),device=tokens.device),lengths)
 maximum=torch.segment_reduce(logits,'max',lengths=lengths)
 exp=(logits-maximum[owner]).exp()
 weights=exp/torch.segment_reduce(exp,'sum',lengths=lengths)[owner]
 return FrozenTokenWeightedSum.apply(tokens,weights,lengths)

def gate(model,optimized=None):
 import copy,types
 torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 for width,count in [(8,91),(8,2500),(5120,37),(5120,2500)]:
  a=model.A2Readouts('hierarchical_learnable',width).cuda();b=copy.deepcopy(a)
  if optimized is not None:b.forward_steps=types.MethodType(optimized.A2Readouts.forward_steps,b)
  b.step_representations=types.MethodType(step_representations,b)
  lens=torch.tensor([count,count+1,count+3,count+2],device='cuda');tokens=torch.randn(int(lens.sum()),width,device='cuda')
  positions=torch.arange(4,device='cuda');starts=torch.zeros(4,dtype=torch.long,device='cuda')
  y=torch.tensor([1,0,0,0],device='cuda');c=torch.tensor([1,1,0,1],device='cuda')
  rng=torch.cuda.get_rng_state();p=a(tokens,lens,positions,starts);loss=model.objective(p,y,c);loss.backward();after=torch.cuda.get_rng_state()
  torch.cuda.set_rng_state(rng);q=b(tokens,lens,positions,starts);ref=model.objective(q,y,c);ref.backward()
  assert torch.equal(p,q) and torch.equal(loss,ref)
  assert all(torch.equal(v.grad,w.grad) for v,w in zip(a.parameters(),b.parameters())),'Parameter gradient differs'
  assert all(torch.equal(v,w) for v,w in zip(a.state_dict().values(),b.state_dict().values()))
  assert torch.equal(after,torch.cuda.get_rng_state())
  o1=torch.optim.Adam(a.parameters(),lr=.001,weight_decay=.0001);o2=torch.optim.Adam(b.parameters(),lr=.001,weight_decay=.0001);o1.step();o2.step()
  assert all(torch.equal(v,w) for v,w in zip(a.parameters(),b.parameters()))
 return dict(status='PASS_EXACT_FROZEN_TOKEN_POOL',outputs_losses_all_parameter_gradients_BN_dropout_RNG_Adam_equal=True,widths=[8,5120],tokens_frozen=True,full_batch_scorer_BN_dropout_retained=True)
