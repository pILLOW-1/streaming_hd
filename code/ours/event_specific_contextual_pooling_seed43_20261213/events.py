from base import *
from state_model import _NativeFilter,torch_filter
from torch import nn
import torch.nn.functional as F

def reduce(x,n):return torch.segment_reduce(x,'sum',lengths=n)
def block(rows,ids):
 data=[rows[j] for j in ids];lengths=[len(a[1]) for a in data]
 sizes=[int(n) for _,arr in data for n in arr]
 raw=torch.from_numpy(np.concatenate([x[0] for x in data]).view(np.int16)).view(torch.bfloat16).cuda().float()
 n=torch.tensor(sizes,device='cuda')
 ix=torch.repeat_interleave(torch.arange(len(n),device='cuda'),n,output_size=len(raw))
 pos=3*(torch.arange(len(raw),device='cuda')-(n.cumsum(0)-n)[ix])/(n[ix]-1).clamp_min(1)
 w=pos.exp();w=w/reduce(w,n)[ix]
 e=reduce(raw*w[:,None],n)
 hist=[]
 for v in e.split(lengths):
  hist.append(torch.cat([v.new_zeros(1,v.shape[1]),v[:-1].cumsum(0)/torch.arange(1,len(v),device=v.device)[:,None]]))
 return raw,e,torch.cat(hist),n,ix,pos,lengths

class Events(nn.Module):
 def __init__(self,k):
  super().__init__();self.k=k
  h=StateModel(5120);self.r=h.recovery;self.b=h.reentry
  if k in ['E1','E3','E4']:
   self.proj=nn.Linear(5120,64,bias=False)
   self.v=nn.Parameter(torch.zeros(2,64))
  if k=='E4':self.U=nn.Linear(64,128,bias=False)
  if k in ['E2','E3','E4']:self.u=nn.Parameter(torch.zeros(2,5120))
 def logits(self,b):
  raw,e,h,n,ix,pos,lengths=b
  W=torch.cat([self.r.weight,self.b.weight]);bias=torch.cat([self.r.bias,self.b.bias])
  if hasattr(self,'proj'):
   z=self.proj(raw)
   if self.k=='E4':
    ctx=self.U(self.proj(h)).view(-1,2,64)
    a=torch.stack([(torch.tanh(z+ctx[:,j][ix])*self.v[j]).sum(-1) for j in range(2)],1)
   else:a=F.linear(torch.tanh(z),self.v)
   a=a+pos[:,None];w=(a-torch.segment_reduce(a.detach(),'max',lengths=n)[ix]).exp()
   z=reduce(w*F.linear(raw,W),n)/reduce(w,n)+bias
  else:z=F.linear(e,W,bias)
  if hasattr(self,'u'):z=z+F.linear(h,self.u)
  return z
 def forward(self,b,q):
  z=self.logits(b);q=q.detach()
  logits=torch.cat([torch.logit(q.double().clamp(1e-15,1-1e-15))[:,None],z.double()],1)
  p=_NativeFilter.apply(logits,b[-1])[:,1]
  return torch.stack([q.double(),torch.maximum(p,q.double())],1)
def gate():
 rows=[(np.random.default_rng(i).normal(size=(6,5120)).astype('f').view('u2')[:,1::2].copy(),[1,2,3])for i in range(2)]
 b=block(rows,[0,1]);assert b[2][[0,3]].abs().max()==0
 torch.testing.assert_close(b[2][2],b[1][:2].mean(0))
 q=torch.linspace(.01,.75,6,device='cuda',requires_grad=True)
 for k in ('E0','E1','E2','E3','E4'):
  torch.manual_seed(42);a=Events(k).cuda()
  out=a(b,q)
  if k=='E0':ref=out.detach()
  torch.testing.assert_close(out,ref,atol=2e-6,rtol=1e-5)
  if k=='E4':
   a.v.data.normal_(0,.1)
   logits=a.logits(b);alt=torch_filter(torch.cat([torch.logit(q.detach().double())[:,None],logits.double()],1),[3,3])[:,1]
   real=a(b,q)[:,1];torch.testing.assert_close(real,alt)
   for x,y in zip(*[torch.autograd.grad(z.sum(),tuple(a.parameters()))for z in (alt,real)]):torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
   assert q.grad is None
 print('PASS gates',flush=True)
