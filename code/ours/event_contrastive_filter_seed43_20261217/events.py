import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from state_model import _NativeFilter,torch_filter

def prepare(rows):
 return rows

def block(rows,ids):
 x=[rows[i] for i in ids]
 return torch.cat(x),[len(e) for e in x]

def pairs(y,c,lengths,device):
 y,c=np.asarray(y,bool),np.asarray(c,bool)
 assert len(c)==sum(lengths)==len(y)
 traj=np.repeat(np.arange(len(lengths)),lengths)
 prev=np.r_[False,c[:-1]]
 prev[np.r_[0,np.cumsum(lengths)[:-1]]]=False
 seen=np.logical_or.accumulate
 hist=np.concatenate([seen(v) for v in np.split(prev,np.cumsum(lengths)[:-1])])
 out=[];counts=[]
 for mask,label in [(prev & ~y,~c),(hist & ~prev & ~y,c)]:
  ix=np.flatnonzero(mask)
  g=traj[ix];t=label[ix]
  other=g[:,None]!=g
  pos=other & (t[:,None]==t)
  ok=pos.any(1)&(other&~pos).any(1)
  counts.append((len(ix),int(ok.sum()),int(t[ok].sum())))
  out.append(tuple(torch.as_tensor(a,device=device) for a in (ix,ix[ok],other[ok],pos[ok])))
 return out,np.array(counts)

def contrast(h,m):
 all_idx,idx,valid,pos=m
 if not len(idx):return h.new_zeros(())
 z=F.normalize(h,dim=-1)
 sim=(z[idx] @ z[all_idx].T)/.1
 return (torch.logsumexp(sim.masked_fill(~valid,-torch.inf),dim=1)-(sim*pos).sum(1)/pos.sum(1)).mean()

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.step=nn.Linear(5120,1)
  self.proj=nn.ModuleList([nn.Linear(5120,64,bias=False) for _ in range(2)])
  self.read=nn.ModuleList([nn.Linear(64,1) for _ in range(2)])
 def forward(self,b,train_aux=False):
  e,lens=b
  h=[p(e)for p in self.proj]
  z=torch.cat([self.step(e)]+[f(x)for f,x in zip(self.read,h)],1)
  p=_NativeFilter.apply(z.double(),lens)[:,:2]
  return (p,h)if train_aux else p

def gate():
 y=[1,0,0,0,0]*2;c=[1,1,0,0,1]*2
 m,n=pairs(y,c,[5,5],'cuda')
 assert n.tolist()==[[4,4,2],[4,4,2]]
 assert m[0][0].tolist()==[1,2,6,7] and m[1][0].tolist()==[3,4,8,9]
 assert not pairs(y[:5],c[:5],[5],'cuda')[1][:,1].any()
 a=Events('E4').cuda()
 b=(torch.randn(10,5120,device='cuda'),[5,5])
 p,h=a(b,True)
 r=torch_filter(torch.cat([a.step(b[0]),a.read[0](h[0]),a.read[1](h[1])],1).double(),[5,5])[:,:2]
 torch.testing.assert_close(p,r)
 for u,v in zip(torch.autograd.grad(p[:,1].sum(),a.parameters(),retain_graph=True),torch.autograd.grad(r[:,1].sum(),a.parameters(),retain_graph=True)):
  torch.testing.assert_close(u,v,rtol=1e-4,atol=1e-5)
 loss=sum(contrast(z,t)for z,t in zip(h,m))
 loss.backward()
 assert a.step.weight.grad is None and all(torch.isfinite(x.weight.grad).all() and x.weight.grad.norm()>0 for x in a.proj)
