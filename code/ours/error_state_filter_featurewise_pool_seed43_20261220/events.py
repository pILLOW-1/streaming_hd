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
  assert k=='FW'
  self.value=nn.Linear(5120,512)
  self.select=nn.Linear(512,512,bias=False)
  self.step=nn.Linear(512,1)
  self.rho=nn.Linear(5120,1)
  self.eta=nn.Linear(5120,1)
 def aggregate(self,x,l):
  v=F.gelu(self.value(x.float()))
  a=self.select(v)
  i=torch.repeat_interleave(torch.arange(len(l),device=x.device),l,output_size=len(x))
  mx=torch.segment_reduce(a.detach(),'max',lengths=l)
  u=(a-mx[i]).exp()
  return torch.segment_reduce(u*v,'sum',lengths=l)/torch.segment_reduce(u,'sum',lengths=l)
 def logits(self,b,y=None):
  z,lens,start,sizes,e=b
  offsets=np.cumsum(lens)-lens
  idx=np.arange(lens.sum())+np.repeat(start-offsets,lens)
  h=self.aggregate(gather(z,idx),torch.as_tensor(lens,device='cuda'))
  return torch.cat((self.step(h),self.rho(e),self.eta(e)),1).double()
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
 torch.manual_seed(42)
 t=prepare([(torch.randn(6,5120,dtype=torch.bfloat16),[1,3,2]),(torch.randn(5,5120,dtype=torch.bfloat16),[5])])
 a=Events('FW').cuda()
 b=block(t,[1,0]);x=a.logits(b)[:,0]
 refs=[]
 for h in t[0].split([1,3,2,5]):
  v=F.gelu(a.value(h.float()))
  w=a.select(v).softmax(dim=0)
  torch.testing.assert_close(w.sum(0),torch.ones_like(w[0]))
  refs.append(a.step((w*v).sum(0)).squeeze())
 ref=torch.stack(refs)[[3,0,1,2]].double()
 torch.testing.assert_close(x,ref,atol=1e-5,rtol=1e-5)
 for grad,want in zip(*(torch.autograd.grad(r.sum(),[a.value.weight,a.select.weight]) for r in (x,ref))):
  torch.testing.assert_close(grad,want,atol=1e-5,rtol=1e-4)
 out,ls=a(b,torch.tensor([0.,1.,0.,1.],device='cuda',dtype=torch.double))
 out[:,1].sum().backward(retain_graph=True)
 assert all(not mod.weight.grad.any() for mod in [a.step,a.select,a.value])
 assert a.rho.weight.grad.abs().sum()>0 and a.eta.weight.grad.abs().sum()>0
 a.zero_grad(set_to_none=True);ls.backward()
 assert all(mod.weight.grad.abs().sum()>0 for mod in [a.value,a.select,a.step])
 print('ISOLATED PASS',flush=True)
