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
 return z,lens[ix],ends[ix],np.diff(tr)[ids].tolist(),e[ix]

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
  self.step=nn.Linear(5120,1);self.variant=k
  self.rho=nn.Linear(5120,1);self.eta=nn.Linear(5120,1)
  self.proj=nn.Linear(5120,128)
  self.enc=nn.TransformerEncoderLayer(128,4,256,.1,'gelu',batch_first=True)
  self.v=nn.Linear(128,1,bias=False)
  nn.init.zeros_(self.v.weight)
 def residual(self,tok,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   x=self.proj(tok)
   h=self.enc(x,src_key_padding_mask=~mask)
  d=h.float() if self.variant=='E1' else h.float()-x.float()
  return (d*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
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
   d=self.residual(tok,torch.as_tensor(mask,device='cuda'))
   s=(self.step(e[idx])+self.v(d)).flatten()
   if y is not None:
    loss=F.binary_cross_entropy_with_logits(s.double(),y[idx],reduction='sum')/len(y)
    loss.backward();step_loss=step_loss+loss.detach()
   vals.append(s.detach());i=j
  logits=torch.cat([torch.cat(vals)[np.argsort(order),None],self.rho(e),self.eta(e)],1).double()
  out=_NativeFilter.apply(logits,sizes)[:,:2]
  if y is not None:return out,step_loss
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
 tok=torch.randn(2,5,5120,device='cuda',dtype=torch.bfloat16)
 mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],device='cuda',dtype=torch.bool)
 a=Events('E1').cuda().eval();b=Events('E2').cuda().eval();b.load_state_dict(a.state_dict())
 with torch.no_grad():
  u=a.residual(tok,mask);v=b.residual(tok,mask)
  with torch.autocast('cuda',dtype=torch.bfloat16):x=a.proj(tok)
  torch.testing.assert_close(u-v,(x.float()*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),atol=1e-5,rtol=1e-5)
  tok[1].zero_();tok[0,3:]=1
  torch.testing.assert_close(u[0],a.residual(tok,mask)[0])
  assert not a.v(u).any()
 print('RESIDUAL PASS',flush=True)
