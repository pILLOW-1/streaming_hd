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
  self.mlp=nn.Sequential(nn.Linear(5120,128),nn.GELU(),nn.Linear(128,128))
  self.u=nn.Linear(128,1,bias=False)
  nn.init.zeros_(self.u.weight)
  if k!='E1':
   self.att=nn.MultiheadAttention(128,4,batch_first=True)
   self.v=nn.Linear(128,1,bias=False)
   nn.init.zeros_(self.v.weight)
  if k=='E3':self.tau=nn.Parameter(torch.zeros(()))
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
   with torch.autocast('cuda',dtype=torch.bfloat16):
    h=self.mlp(x)
    res=self.u(h)
    if self.k!='E1':
     ctx=self.att(h,h,h,key_padding_mask=mask,need_weights=False)[0]
     res=res+self.v(ctx)
   a=prior.masked_fill(mask,-torch.inf).softmax(1)
   r=res.squeeze(-1).double()
   mean=(a*r).sum(1)
   if self.k=='E3':
    s=F.linear(x.float(),self.step.weight).squeeze(-1).double()+r
    diff=s-(a*s).sum(1,keepdim=True)
    tau=self.tau.double()
    safe=tau.clamp_min(1e-5)
    exact=torch.logsumexp(a.log()+safe*diff,1)/safe
    mean=mean+torch.where(tau<1e-5,.5*tau*(a*diff.square()).sum(1),exact)
   values.append(mean)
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
 for k in ('E1','E2','E3'):
  a=Events(k).cuda();b=block(t,[0])
  v=a.logits(b)[:,0]
  torch.testing.assert_close(v,a.step(t[-1]).flatten().double())
  out,ls=a(b,torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
  out[:,1].sum().backward(retain_graph=True)
  assert all(p.grad is None or not p.grad.any() for n,p in a.named_parameters() if not n.startswith(('rho','eta')))
  a.zero_grad(set_to_none=True);ls.backward()
  assert a.u.weight.grad.abs().sum()>0
  if k!='E1':assert a.v.weight.grad.abs().sum()>0
  if k=='E3':
   assert a.tau.grad.abs()>0
   a.tau.data.fill_(1.)
   ref=[torch.logsumexp(y+torch.linspace(0,3,len(y),device='cuda').double().log_softmax(0),0) for y in a.step(t[0].float()).flatten().double().split([2,3,4])]
   torch.testing.assert_close(a.logits(b)[:,0],torch.stack(ref),atol=1e-5,rtol=1e-5)
 print('ISOLATED PASS',flush=True)
