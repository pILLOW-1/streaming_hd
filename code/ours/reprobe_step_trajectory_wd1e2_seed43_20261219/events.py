import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from models import ReProbe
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
  self.step=ReProbe(5120)

 def forward(self,b,y=None):
  z,lens,start,sizes,e=b
  order=np.argsort(lens,kind='stable')
  vals=[];i=0;step_loss=0
  while i<len(order):
   j=i+1
   while j<len(order) and (j-i+1)*lens[order[j]]<=12288 and lens[order[j]]<=max(32,2*lens[order[i]]):j+=1
   idx=order[i:j];pos=np.arange(lens[idx[-1]])[None,:]
   mask=pos<lens[idx,None]
   tok=gather(z,np.where(mask,start[idx,None]+pos,0))
   with torch.autocast('cuda',dtype=torch.bfloat16):
    s=-self.step(tok,torch.as_tensor(mask,device='cuda')).float()
   if y is not None:
    loss=F.binary_cross_entropy_with_logits(s.double(),y[idx],reduction='sum')/len(y)
    loss.backward();step_loss=step_loss+loss.detach()
   vals.append(s.detach());i=j
  if y is not None:return step_loss
  return torch.cat(vals)[np.argsort(order)].double().sigmoid()

def gate():
 torch.manual_seed(42)
 net=Events("ReProbeStepWD").cuda()
 z=torch.randn(19,5120,device="cuda",dtype=torch.bfloat16)
 x=prepare([(z[:10],[3,7]),(z[10:],[5,4])])
 b=block(x,[1,0])
 torch.backends.mha.set_fastpath_enabled(False)
 with torch.no_grad():
  net.eval()
  s=net(b)
  with torch.autocast("cuda",dtype=torch.bfloat16):
   ref=torch.cat([-net.step(z[i:j][None]).float() for i,j in [(10,15),(15,19),(0,3),(3,10)]])
  torch.testing.assert_close(s,ref.double().sigmoid(),atol=.01,rtol=.01)
 net.train()
 loss=net(b,torch.tensor([0.,1.,1.,0.],device="cuda",dtype=torch.double))
 assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
 print('PASS ReProbe ordering, sign, backward')
