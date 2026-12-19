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
 for i,(x,ns) in enumerate(rows):
  z[ends[tr[i]]:ends[tr[i+1]]].copy_(x)
  rows[i]=None
 return z,lens,ends,tr,None

def block(rows,ids):
 z,lens,ends,tr,e=rows
 ix=np.concatenate([np.arange(tr[i],tr[i+1]) for i in ids])
 return z,lens[ix],ends[ix],np.diff(tr)[ids].tolist(),None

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
  self.proj=nn.Sequential(nn.Linear(5120,1024),nn.LayerNorm(1024),nn.GELU(),nn.Dropout(.1),
                          nn.Linear(1024,512),nn.LayerNorm(512),nn.GELU())
  self.heads=nn.Linear(512,3)
 def logits(self,b,y=None):
  z,lens,start,sizes,_=b
  cum=np.cumsum(lens)
  idx=np.arange(cum[-1])+np.repeat(start-(cum-lens),lens)
  tok=gather(z,idx)
  lengths=torch.as_tensor(lens,device='cuda',dtype=torch.long)
  rel=(np.arange(cum[-1])-np.repeat(cum-lens,lens))/np.repeat(np.maximum(1,lens-1),lens)
  w=torch.as_tensor(np.exp(3*rel),device='cuda',dtype=torch.float32)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.proj(tok)
  den=torch.segment_reduce(w,'sum',lengths=lengths)
  e=torch.segment_reduce(h.float()*w[:,None],'sum',lengths=lengths)/den[:,None]
  return self.heads(e).double()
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
 print('GATE PASS',flush=True)

def verify():
 gate()
 a=Events('TokenMLP').cuda().eval()
 x=torch.randn(10,5120,dtype=torch.bfloat16)
 rows=prepare([(x[:6],[1,2,3]),(x[6:],[2,2])])
 b=block(rows,[1,0])
 with torch.no_grad():
  with torch.autocast('cuda',dtype=torch.bfloat16):
   u=a.proj(torch.cat([x[6:],x[:6]]).cuda()).float()
  ref=torch.stack([(torch.linspace(0,3,len(h),device='cuda').softmax(0)[:,None]*h).sum(0) for h in u.split([2,2,1,2,3])])
  torch.testing.assert_close(a.logits(b),a.heads(ref).double(),atol=1e-5,rtol=1e-5)
 a(b)[:,1].sum().backward()
 assert not a.heads.weight.grad[0].any() and a.heads.weight.grad[1:].abs().sum(1).min()>0
 assert a.proj[0].weight.grad.abs().sum()>0
 print('ISOLATED PASS',flush=True)
