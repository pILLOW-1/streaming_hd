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
def transport(z, mask, prototypes, eps=32., steps=20):
    # [batch, class, token, prototype]. Uniform mass on real tokens only.
    z=z.float()
    k=prototypes.shape[1]
    cost=(z.square().sum(-1)[:,None,:,None]+prototypes.square().sum(-1)[None,:,None,:]
          -2*(z[:,None]@prototypes.transpose(-1,-2)))
    mass=mask[:,None,:,None].float()/mask.sum(1)[:,None,None,None]
    cost=cost/(10**.5)
    kernel=-cost/eps
    v=0.
    for _ in range(steps):
        plan=(kernel+v).softmax(-1)*mass
        v=v-(k*plan.sum(-2,keepdim=True)).clamp_min(1e-30).log()
    log_cond=(kernel+v).log_softmax(-1)
    plan=mass*log_cond.exp()
    # The entropy contribution of the row marginal cancels between classes.
    return (plan*(cost+eps*log_cond)).sum((-1,-2)),plan


class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  self.step,self.rho,self.eta=[nn.Linear(5120,1) for _ in range(3)]
  self.prototypes=nn.Parameter(torch.randn(2,8,5120))
  self.gamma=nn.Parameter(torch.zeros(1))
 def logits(self,b,y=None):
  z,lens,start,sizes,e=b[:5]
  if len(b)==5:
   packed=[]
   order=np.argsort(lens,kind='stable')
   lo=0
   while lo<len(order):
    hi=lo+1
    while hi<len(order) and (hi-lo+1)*lens[order[hi]]<=16384:hi+=1
    ids=order[lo:hi];lo=hi
    n=lens[ids,None];j=np.arange(n.max())
    idx=start[ids,None]+np.minimum(j,n-1)
    packed.append((gather(z,idx),torch.as_tensor(j>=n,device='cuda'),torch.as_tensor(3*j/np.maximum(n-1,1),device='cuda')))
   b.append((packed,torch.as_tensor(order.argsort(),device='cuda')))
  packed,inv=b[5];values=[]
  for x,mask,prior in packed:
   h=F.normalize(x.float(),dim=-1)*(5120**.5)
   cost,_=transport(h,~mask,self.prototypes)
   values.append(self.gamma*(cost[:,0]-cost[:,1]))
  q=self.step(e).flatten().double()+torch.cat(values)[inv]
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
 for k in ('OT',):
  a=Events(k).cuda();b=block(t,[0])
  v=a.logits(b)[:,0]
  torch.testing.assert_close(v,a.step(t[-1]).flatten().double())
  out,ls=a(b,torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
  out[:,1].sum().backward(retain_graph=True)
  assert all(p.grad is None or not p.grad.any() for n,p in a.named_parameters() if not n.startswith(('rho','eta')))
  a.zero_grad(set_to_none=True);ls.backward()
  assert a.gamma.grad.abs().sum()>0
  a.zero_grad(set_to_none=True)
  with torch.no_grad():a.gamma.fill_(.01)
  a.logits(b)[:,0].sum().backward()
  assert a.prototypes.grad.norm()>0 and torch.isfinite(a.prototypes.grad).all()
  mask=torch.arange(7,device='cuda')[None,:]<torch.tensor([[1],[5],[7]],device='cuda')
  d,p=transport(torch.randn(3,7,5120,device='cuda'),mask,a.prototypes)
  torch.testing.assert_close(p.sum(-1),(mask/mask.sum(1,keepdim=True))[:,None].expand(-1,2,-1))
  assert (p.sum(-2)-.125).abs().max()<.003
 print('ISOLATED PASS',flush=True)
