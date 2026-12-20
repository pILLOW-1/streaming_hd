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
"""Three explicitly scoped frozen-feature probes. No forward accepts labels."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models import ReProbe
class Arm(ReProbe):
 def __init__(self,k,width=5120):
  super().__init__(width)
  self.k=k
  if k=='E0':self.projection=nn.Linear(width,512)
  if k in ['E0','E1']:del self.encoder
  if k=='E2':
   self.ff=self.encoder.layers[0]
   del self.encoder,self.ff.self_attn,self.ff.norm1
 def forward(self,x,mask):
  if self.k=='E3':return super().forward(x,mask)
  z=self.projection(x)
  if self.k=='E2':
   l=self.ff
   z=l.norm2(z+l.dropout2(l.linear2(l.dropout(l.activation(l.linear1(z))))))
  return self.readout((z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)).squeeze(-1)

def verify():
 torch.set_num_threads(1)
 x=torch.randn(2,6,8)
 mask=torch.arange(6)[None,:]<torch.tensor([[3],[6]])
 torch.manual_seed(42)
 ref=ReProbe(8).eval()
 for k in ['E0','E1','E2','E3']:
  torch.manual_seed(42)
  model=Arm(k,8).eval()
  assert torch.equal(model.readout[0].weight,ref.readout[0].weight)
  p=model(x,mask)
  torch.testing.assert_close(p[:1],model(x[:1,:3],mask[:1,:3]),atol=1e-5,rtol=1e-5)
  if k=='E3':torch.testing.assert_close(p,ref(x,mask))
  p.sum().backward()
  assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in model.parameters())
 print('ISOLATED PASS',flush=True)
