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

@torch.no_grad()
def bins(rows):
 z,lens,ends,tr,e=rows
 if len(lens)>40000:
  import tempfile,shutil
  assert shutil.disk_usage('/tmp').free>len(lens)*8*5120*4+2**30
  with tempfile.TemporaryFile(dir='/tmp') as fp:
   fp.truncate(len(lens)*8*5120*4)
   out=torch.from_numpy(np.memmap(fp,dtype=np.float32,mode='r+',shape=(len(lens),8,5120)))
 else:out=torch.empty((len(lens),8,5120),device='cuda')
 for first in range(0,len(lens),256):
  last=min(first+256,len(lens))
  n=lens[first:last,None]
  a=ends[first:last,None]+n*np.arange(8)//8
  b=ends[first:last,None]+(n*np.arange(1,9)+7*(n<8))//8
  lengths=(b-a).reshape(-1)
  assert lengths.min()>0
  lo=ends[first];hi=ends[last]
  v=z[lo:hi].cuda().float()
  if n.min()<8:
   offset=np.cumsum(lengths)-lengths
   ix=np.repeat(a.ravel()-lo-offset,lengths)+np.arange(lengths.sum())
   v=v[torch.as_tensor(ix,device='cuda')]
  out[first:last]=torch.segment_reduce(v,'mean',lengths=torch.as_tensor(lengths,device='cuda')).view(-1,8,5120)
 assert all(torch.isfinite(u.cuda()).all() for u in out.split(512))
 return out,tr,e

def block(rows,ids):
 z,tr,e=rows
 ix=np.concatenate([np.arange(tr[i],tr[i+1]) for i in ids])
 return z,ix,e[ix],np.diff(tr)[ids].tolist()

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  self.step,self.rho,self.eta=[nn.Linear(5120,1) for _ in range(3)]
 def logits(self,b,y=None):
  z,ix,e,_=b
  return torch.cat((self.step(z[self.k][ix]),self.rho(e),self.eta(e)),1).double()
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
 z=torch.randn(23,5120,dtype=torch.bfloat16)
 t=prepare([(z,[2,8,13])])
 v,tr,e=bins(t)
 torch.testing.assert_close(v[0].cpu(),F.adaptive_avg_pool1d(z[:2].float().T,8).T)
 torch.testing.assert_close(v[1].cpu(),z[2:10].float())
 torch.testing.assert_close(v[2,7].cpu(),z[21:].float().mean(0))
 a=Events('E1').cuda()
 out,ls=a(block(({'E1':v.mean(1)},tr,e),[0]),torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
 out[:,1].sum().backward(retain_graph=True)
 assert not a.step.weight.grad.any() and a.rho.weight.grad.abs().sum()>0 and a.eta.weight.grad.abs().sum()>0
 ls.backward();assert a.step.weight.grad.abs().sum()>0
 print('ISOLATED PASS',flush=True)
