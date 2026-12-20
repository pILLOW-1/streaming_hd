import torch,numpy as np
from torch import nn
from torch.nn import functional as F

from state_model import _NativeFilter,native_kernel,torch_filter

def prepare(rows,q=None):
 lens=np.array([l for z,ns in rows for l in ns]);ends=np.r_[0,np.cumsum(lens)]
 tr=np.r_[0,np.cumsum([len(ns)for z,ns in rows])]
 total=ends[-1]
 dev='cuda' if total<570000 else 'cpu'
 z=torch.empty((total,5120),device=dev,dtype=torch.bfloat16)
 pooled=[]
 for i,(x,ns) in enumerate(rows):
  z[ends[tr[i]]:ends[tr[i+1]]].copy_(x)
  rows[i]=None
  w=torch.cat([torch.linspace(0,1,n) for n in ns]).mul_(3).exp_()
  ws=torch.segment_reduce(w,'sum',lengths=torch.tensor(ns))
  v=torch.segment_reduce(x.float()*w[:,None],'sum',lengths=torch.tensor(ns))
  pooled.append(v/ws[:,None])
 return z,lens,ends,tr,torch.cat(pooled).cuda()

def block(rows,ids):
 z,lens,ends,tr,e=rows
 ix=np.concatenate([np.arange(tr[i],tr[i+1]) for i in ids])
 return [z,lens[ix],ends[ix],np.diff(tr)[ids].tolist(),e[ix]]

_buf=None
def gather(z,idx):
 global _buf
 if z.is_cuda:return z[torch.as_tensor(idx,device=z.device)]
 n=idx.size
 if _buf is None or _buf.size(0)<n:
  _buf=torch.empty((max(n,12288),z.shape[1]),dtype=z.dtype,pin_memory=True)
 out=_buf[:n]
 torch.index_select(z,0,torch.from_numpy(idx.reshape(-1)),out=out)
 return out.view(*idx.shape,z.shape[1]).cuda(non_blocking=False)
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  self.step,self.rho,self.eta=[nn.Linear(5120,1) for _ in range(3)]
  self.bias=nn.Parameter(torch.tensor(float(np.log(np.expm1(.9999)))))
  if k!='E1': self.v=nn.Parameter(torch.zeros(1,5120))
 def logits(self,b,y=None):
  z,lens,start,sizes,e=b[:5]
  if len(b)==5:
   offsets=np.cumsum(lens)-lens
   idx=np.arange(lens.sum())+np.repeat(start-offsets,lens)
   x=gather(z,idx).float()
   l=torch.as_tensor(lens,device='cuda',dtype=torch.long)
   i=torch.repeat_interleave(torch.arange(len(lens),device='cuda'),l,output_size=len(idx))
   j=torch.arange(len(idx),device='cuda')-torch.as_tensor(offsets,device='cuda')[i]
   b.append((x,torch.segment_reduce(x,'mean',lengths=l),3*j.double()/l[i],i,l))
  x,means,prior,i,l=b[5]
  a=prior if self.k!='E3' else torch.zeros_like(prior)
  tau=F.softplus(self.bias.expand(len(l)) if self.k=='E1' else F.linear(means,self.v).flatten()+self.bias).double()+.0001
  def lse(v):
   mx=torch.segment_reduce(v.detach(),'max',lengths=l)
   return mx+torch.segment_reduce((v-mx[i]).exp(),'sum',lengths=l).log()
  s=F.linear(x,self.step.weight).flatten().double()
  q=tau*(lse(s/tau[i]+a)-lse(a))+self.step.bias
  return torch.stack([q,self.rho(e).flatten(),self.eta(e).flatten()],1)
 def forward(self,b,y=None):
  logits=self.logits(b,y)
  out=_NativeFilter.apply(logits,b[3])[:,:2]
  if y is not None:return out,F.binary_cross_entropy_with_logits(logits[:,0],y)
  return out

def gate():
 torch.set_num_threads(1)
 assert native_kernel() is not None
 torch.backends.mha.set_fastpath_enabled(False)
 x=torch.randn(8,3,device='cuda',dtype=torch.double,requires_grad=True)
 a=_NativeFilter.apply(x,[3,5]);b=torch_filter(x,[3,5]);torch.testing.assert_close(a,b)
 a[:,1].sum().backward();assert not x.grad[:,0].any() and x.grad[:,1:].abs().sum()>0
 z=torch.randn(9,5120,dtype=torch.bfloat16)
 p=prepare([(z,[2,3,4])])
 torch.testing.assert_close(p[-1][1].cpu(),(z[2:5].float()*torch.linspace(0,3,3).softmax(0)[:,None]).sum(0),rtol=1e-4,atol=1e-5)
 print('GATE PASS',flush=True)

def verify():
 gate()
 t=prepare([(torch.randn(9,5120,dtype=torch.bfloat16),[2,3,4])])
 for k in ('E1','E2','E3'):
  a=Events(k).cuda();b=block(t,[0])
  v=a.logits(b)[:,0]
  s=a.step(t[0].float()).flatten().double()
  ref=[]
  for part in s.split([2,3,4]):
   w=torch.arange(len(part),device='cuda').double()*(0 if k=='E3' else 3)/len(part)
   ref.append(torch.logsumexp(part+w.log_softmax(0),0))
  torch.testing.assert_close(v,torch.stack(ref),atol=1e-5,rtol=1e-5)
  out,ls=a(b,torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
  out[:,1].sum().backward(retain_graph=True)
  assert all(p.grad is None or not p.grad.any() for n,p in a.named_parameters() if not n.startswith(('rho','eta')))
  assert all(layer.weight.grad.abs().sum()>0 for layer in (a.rho,a.eta))
  a.zero_grad(set_to_none=True);ls.backward()
  assert a.step.weight.grad.abs().sum()>0 and a.bias.grad.abs()>0
  if k!='E1':assert a.v.grad.abs().sum()>0
 print('ISOLATED PASS',flush=True)
